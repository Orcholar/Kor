"""Reusable effect kernels on a sample buffer: a fire simulation (heat field: base, step, draw), smoke,
embers, water reflection, fog, weather particles (rain, snow, leaves, fireflies) and wind-blown snow."""

from __future__ import annotations

import warp as wp

from .gpu import clip3, comp, fmodp, ramp


@wp.kernel
def k_reflect(out: wp.array2d(dtype=wp.vec3), wl: int, H: int, W: int, sx: int, sy: int, t: float, water: wp.vec3):
    r, j = wp.tid()
    i = r + wl
    dep = float(i - wl + 1) / float(H - wl)
    src = wp.clamp(wl - 1 - (i - wl), 0, wl - 1)
    rr = float(i) / float(sy)
    cx = float(j) / float(sx)
    rip = wp.sin(rr * 1.4 + t * 1.3 + cx * 0.05) * 0.6 + wp.sin(rr * 0.55 - t * 0.8 + cx * 0.21) * 0.4
    sc = wp.clamp(j + int(rip * (0.4 + 2.2 * dep) * float(sx)), 0, W - 1)
    px = out[src, sc]
    refl = (px * 0.58 + water * 0.30 * (1.0 + dep)) * (1.0 - 0.32 * dep)
    c = refl
    if rip > 0.72:
        ink = float(0.34)
        if rip > 0.9:
            ink = 0.476
        c = comp(refl, clip3(refl * 1.35 + wp.vec3(0.04, 0.04, 0.04)), ink)
    out[i, j] = c


@wp.kernel
def k_fire_base(heat: wp.array2d(dtype=float), prof: wp.array(dtype=float), fh: int, level: float,
                kick: float, seed: int):
    x = wp.tid()
    st = wp.rand_init(seed, x)
    p = prof[x]
    heat[fh, x] = wp.clamp(p * (0.6 + 0.4 * wp.randf(st)) * (0.85 + 0.25 * level) + 0.35 * kick * p, 0.0, 1.0)


@wp.kernel
def k_fire_step(src: wp.array2d(dtype=float), dst: wp.array2d(dtype=float), fh: int, fw: int, seed: int):
    y, x = wp.tid()
    if y == fh:
        dst[y, x] = src[y, x]
        return
    st = wp.rand_init(seed, y * fw + x)
    sxp = wp.clamp(x + int(wp.randf(st) * 3.0) - 1, 0, fw - 1)
    cool = wp.randf(st) * 2.4 / float(fh)
    dst[y, x] = wp.max(src[y + 1, sxp] - cool, 0.0)


@wp.kernel
def k_fire_draw(out: wp.array2d(dtype=wp.vec3), heat: wp.array2d(dtype=float), y0: int, x0: int, H: int, W: int,
                fx: wp.array(dtype=float), fc: wp.array(dtype=wp.vec3), ramp_ink: wp.array(dtype=float)):
    y, x = wp.tid()
    py = y0 + y
    px = x0 + x
    if py < 0 or py >= H or px < 0 or px >= W:
        return
    h = wp.pow(heat[y, x], 0.85)
    if h > 0.07:
        col = ramp(fx, fc, h)
        bg = out[py, px] * (1.0 - h) + col * h
        n = ramp_ink.shape[0]
        out[py, px] = comp(bg, col, ramp_ink[wp.clamp(int(h * float(n - 1) + 0.5), 0, n - 1)])


@wp.kernel
def k_smoke(out: wp.array2d(dtype=wp.vec3), fx: float, top: float, fw: float, H: int, sy: int, t: float, col: wp.vec3):
    i, j = wp.tid()
    fi = float(i)
    if fi >= top:
        return
    rise = wp.clamp((top - fi) / (float(H) * 0.5), 0.0, 1.0)
    sway = wp.sin(fi * 0.18 / float(sy) - t * 1.1) * fw * 0.35 * (0.3 + rise)
    u = (float(j) - fx - sway) / (fw * (0.25 + 0.8 * rise))
    wisp = wp.exp(-u * u) * (0.55 + 0.45 * wp.sin(fi * 0.4 / float(sy) + t * 1.7)) * (1.0 - rise)
    c = out[i, j]
    out[i, j] = c + (col - c) * (wisp * 0.22)


@wp.kernel
def k_embers(out: wp.array2d(dtype=wp.vec3), ex: wp.array(dtype=float), ey: wp.array(dtype=float),
             evy: wp.array(dtype=float), life: wp.array(dtype=float), eph: wp.array(dtype=float),
             fxc: float, fb: float, fw: float, fh: float, t: float, dt: float, kick: float, seed: int,
             sx: int, sy: int, W: int, H: int, fx: wp.array(dtype=float), fc: wp.array(dtype=wp.vec3)):
    p = wp.tid()
    st = wp.rand_init(seed, p)
    if life[p] <= 0.0:
        if wp.randf(st) < 0.08 + 0.4 * kick:
            ex[p] = fxc + (wp.randf(st) - 0.5) * fw * 0.66
            ey[p] = fb - wp.randf(st) * fh * 0.6
            evy[p] = (0.5 + 0.7 * wp.randf(st)) * float(sy)
            life[p] = 0.6 + 0.4 * wp.randf(st)
        return
    ey[p] = ey[p] - evy[p] * dt * 30.0
    ex[p] = ex[p] + wp.sin(t * 3.0 + eph[p]) * 0.3 * float(sx)
    life[p] = life[p] - dt * (0.3 + 0.25 * wp.randf(st))
    lf = life[p]
    x = int(ex[p])
    y = int(ey[p])
    if lf > 0.0 and y >= 0 and y < H and x >= 0 and x < W:
        ink = float(0.17)
        if lf > 0.6:
            ink = 0.765
        out[y, x] = comp(out[y, x], ramp(fx, fc, 0.6 + 0.4 * lf) * lf, ink)


@wp.kernel
def k_fog(out: wp.array2d(dtype=wp.vec3), X: wp.array2d(dtype=float), Y: wp.array2d(dtype=float), H: int,
          t: float, amount: float, fc: wp.vec3):
    i, j = wp.tid()
    f = amount * (0.55 + 0.45 * wp.sin(X[i, j] * 1.6 + t * 0.06 + wp.sin(Y[i, j] * 2.5 + t * 0.04)))
    f = f * (0.45 + 0.55 * float(i) / float(H - 1))
    c = out[i, j]
    out[i, j] = c + (fc - c) * (f * 0.85)


@wp.kernel
def k_particles(out: wp.array2d(dtype=wp.vec3), x: wp.array(dtype=float), y: wp.array(dtype=float),
                v: wp.array(dtype=float), ph: wp.array(dtype=float), ang: wp.array(dtype=float),
                col: wp.array(dtype=wp.vec3), kind: int, wind: float, t: float, dt: float, kick: float,
                lum: float, W: int, H: int, sx: int, sy: int, a: float, seed: int):
    p = wp.tid()
    st = wp.rand_init(seed, p)
    step = dt * 30.0
    fW = float(W)
    fH = float(H)
    if kind == 0:      # rain
        y[p] = y[p] + v[p] * step * float(sy) * 1.1
        x[p] = x[p] + wind * v[p] * step * float(sy) * a / 2.0
    elif kind == 1:    # snow
        y[p] = y[p] + v[p] * step * float(sy) * 0.16
        x[p] = x[p] + (wp.sin(t * 0.9 + ph[p]) * 0.3 + wind * 0.5) * step * float(sx) * 0.4
    elif kind == 2:    # leaves / petals
        y[p] = y[p] + v[p] * step * float(sy) * 0.11
        x[p] = x[p] + (wp.sin(t * 1.3 + ph[p]) * 0.7 + wind) * step * float(sx) * 0.35
    else:              # fireflies wander
        ang[p] = ang[p] + wp.randn(st) * 0.35
        x[p] = x[p] + wp.cos(ang[p]) * 0.25 * float(sx) * step
        y[p] = wp.clamp(y[p] + wp.sin(ang[p]) * 0.12 * float(sy) * step, fH * 0.4, fH - 1.0)
    if y[p] >= fH:
        y[p] = y[p] - fH
        x[p] = wp.randf(st) * fW
    x[p] = fmodp(x[p], fW)
    ix = int(x[p])
    iy = int(y[p])
    if kind == 0:
        c = wp.vec3(0.59, 0.67, 0.84) * (0.45 + 0.55 * lum) * (0.6 + 0.4 * (v[p] - 0.7) / 0.6)
        for k in range(sy):
            yy = iy - k
            if yy >= 0 and yy < H:
                out[yy, ix] = comp(out[yy, ix], c, 0.51)
    elif kind == 1:
        ink = float(0.17)
        if v[p] > 1.1:
            ink = 0.765
        c = wp.vec3(0.96, 0.97, 1.0) * (0.55 + 0.45 * lum) * (0.75 + 0.25 * v[p]) / 1.3
        if iy < H:
            out[iy, ix] = comp(out[iy, ix], c, ink)
    elif kind == 2:
        g = int(fmodp(t * 3.0 * v[p] + ph[p], 4.0))
        ink = float(0.17)
        if g == 0:
            ink = 0.476
        elif g == 1:
            ink = 0.204
        if iy < H:
            out[iy, ix] = comp(out[iy, ix], col[p] * (0.4 + 0.6 * lum), ink)
    else:
        s = wp.max(wp.sin(t * 1.6 + ph[p]), 0.0)
        b = s * s * s + 0.6 * kick
        if b > 0.08 and iy < H:
            bb = wp.min(b, 1.0)
            glow = wp.vec3(0.59, 0.82, 0.24) * bb
            out[iy, ix] = out[iy, ix] + glow * 0.35
            xl = wp.max(ix - sx, 0)
            xr = wp.min(ix + sx, W - 1)
            out[iy, xl] = out[iy, xl] + glow * 0.15
            out[iy, xr] = out[iy, xr] + glow * 0.15
            ink = float(0.17)
            if b > 0.6:
                ink = 0.765
            out[iy, ix] = comp(out[iy, ix], wp.vec3(0.87, 1.0, 0.47) * bb, ink)


@wp.kernel
def k_smoke_wind(out: wp.array2d(dtype=wp.vec3), fx: float, top: float, fw: float, H: int, W: int, sy: int,
                 t: float, wind: float, col: wp.vec3):
    i, j = wp.tid()
    fi = float(i)
    if fi >= top:
        return
    rise = wp.clamp((top - fi) / (float(H) * 0.5), 0.0, 1.0)
    sway = wp.sin(fi * 0.18 / float(sy) - t * 1.1) * fw * 0.35 * (0.3 + rise) + wind * rise * float(W) * 0.12
    u = (float(j) - fx - sway) / (fw * (0.25 + 0.8 * rise))
    wisp = wp.exp(-u * u) * (0.55 + 0.45 * wp.sin(fi * 0.4 / float(sy) + t * 1.7)) * (1.0 - rise)
    c = out[i, j]
    out[i, j] = c + (col - c) * (wisp * 0.11)


@wp.kernel
def k_snow(out: wp.array2d(dtype=wp.vec3), x: wp.array(dtype=float), y: wp.array(dtype=float),
           v: wp.array(dtype=float), ph: wp.array(dtype=float), t: float, dt: float, wind: float, fall: float,
           W: int, H: int, sx: int, sy: int, col: wp.vec3, n: int):
    p = wp.tid()
    if p >= n:                      # launched for every flake; the first n fall (keeps the launch size fixed, so a
        return                      # changing amount of snow doesn't change the frame's CUDA graph)
    step = dt * 30.0
    y[p] = y[p] + v[p] * step * float(sy) * fall
    x[p] = fmodp(x[p] + (wp.sin(t * 0.9 + ph[p]) * 0.3 + wind * 2.0) * step * float(sx) * 0.4 * v[p], float(W))
    if y[p] >= float(H):
        y[p] = y[p] - float(H)
    ix = int(x[p])
    iy = int(y[p])
    c = col * (0.7 + 0.3 * v[p])
    if iy >= 0 and iy < H:
        ink = float(0.17)
        if v[p] > 1.1:
            ink = 0.6
        out[iy, ix] = comp(out[iy, ix], c, ink)
        if wind > 1.0 and v[p] > 0.9:                     # in a storm, flakes streak sideways
            n = int(wp.min(wind, 3.0))
            for k in range(1, n + 1):
                xx = ix - k * sx
                if xx < 0:
                    xx = xx + W
                out[iy, xx] = comp(out[iy, xx], c, 0.3 / float(k))


@wp.kernel
def k_flame(out: wp.array2d(dtype=wp.vec3), cx: float, base: float, w: float, h: float, t: float, seed: int,
            H: int, W: int, fx: wp.array(dtype=float), fc: wp.array(dtype=wp.vec3), bands: int):
    """A flame for the pixel look, standing on (cx, base), about w wide and h high: tongues of rising noise in `bands`
    flat colours. Stateless, so it runs at any frame rate. Launch it over (ceil(1.25 h), ceil(1.5 w)).
    (The k_fire_* simulation copies values between neighbours, which shows as horizontal streaks at one pixel per
    sample.)"""
    i, j = wp.tid()
    py = int(base) - 1 - i
    px = int(cx - 0.75 * w) + j
    if py < 0 or py >= H or px < 0 or px >= W:
        return
    v = (float(i) + 0.5) / h                                 # 0 at the base, 1 at the usual tip
    if v >= 1.25:
        return
    x = float(px) + 0.5 - cx
    s = wp.uint32(seed)
    up = t * 2.6
    x = x + w * 0.16 * v * wp.noise(s, wp.vec2(t * 1.7, v * 1.5 - up * 0.5))
    n = wp.noise(s + wp.uint32(1), wp.vec2(x / w * 4.5, v * 3.0 - up))
    n = n + 0.5 * wp.noise(s + wp.uint32(2), wp.vec2(x / w * 9.0, v * 6.0 - up * 1.7))
    half = w * 0.5 * wp.sqrt(wp.clamp(1.15 - v, 0.0, 1.0)) * (0.82 + 0.35 * wp.min(v * 5.0, 1.0))
    d = x / wp.max(half, 0.5)
    # (kept above 0: at v = 1.25 nothing would hold the noise in, and beyond it the sign turns over and fills the row)
    heat = (1.0 - d * d) * wp.max(1.25 - v, 0.04) + n * (0.35 + 0.9 * v) - 0.12
    if heat <= 0.12:
        return
    q = wp.min(wp.floor(heat * float(bands)) + 1.0, float(bands)) / float(bands)
    out[py, px] = ramp(fx, fc, q)
