"""DSP and the synthesis engine shared by every instrument.

A pitched note is
  · a pitch curve per 10 ms frame (vibrato, drift, glides, grace notes, trills, bends; any microtonal pitch),
  · a harmonic spectrum per frame, turned into one wavetable period each (batched inverse FFT),
  · one or more *players* reading those tables, each with its own small detune, vibrato, timing, loudness
    wobble and place on the stage. A section of four cellos is four players; that ensemble spread (chorus,
    beating, width) is most of what makes strings, brass and choirs sound real rather than synthetic.
"""

from __future__ import annotations

import math
import zlib

import numpy as np

SR = 44100
F32 = np.float32
FRAME = 0.01            # spectral frame period, seconds
TABLE = 2048            # wavetable length (up to 1023 harmonics)
TAU = 2 * np.pi
NOTE_NAMES = ["C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B"]


def mtof(m):
    return 440.0 * 2 ** ((np.asarray(m, dtype=float) - 69) / 12)


def pname(m):
    r = round(float(m))
    return NOTE_NAMES[r % 12] + ("~" if abs(m - r) > 0.3 else "")


# ── filters and convolution ─────────────────────────────────────────────────

def fft_filter(x, lo=None, hi=None, order=4):
    """Smooth band filter in the frequency domain (whole notes and one-shots)."""
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    g = np.ones_like(f)
    if lo:
        g /= 1 + (lo / np.maximum(f, 1.0)) ** order
    if hi:
        g /= 1 + (f / hi) ** order
    if X.ndim == 2:
        g = g[:, None]
    return np.fft.irfft(X * g, len(x), axis=0)


_BANK = {}
BANK_LEN = 1 << 19      # ~11.9 s of each band


def band_noise(rng, n, lo=None, hi=None, order=4, shape=None, key=None):
    """Unit-variance band-limited noise of length n: a random slice of a long buffer filtered once per band
    (fft_filter / fft_shape of fresh white noise per note cost ~30% of a dense score's render time). The
    buffer is stationary noise, so a slice has the same spectrum and statistics; it is longer than any note
    but the rare longest (those are filtered directly)."""
    if n > BANK_LEN // 2:
        x = fft_shape(rng.standard_normal(n), shape) if shape else fft_filter(rng.standard_normal(n), lo, hi, order)
        return x / (x.std() + 1e-9)
    k = key if shape else (lo, hi, order)
    buf = _BANK.get(k)
    if buf is None:
        g = np.random.default_rng(zlib.crc32(repr(k).encode()))       # same bank every run
        buf = fft_shape(g.standard_normal(BANK_LEN), shape) if shape else \
            fft_filter(g.standard_normal(BANK_LEN), lo, hi, order)      # circular: the buffer wraps seamlessly
        buf = (buf / (buf.std() + 1e-12)).astype(F32)
        _BANK[k] = buf
    i = int(rng.integers(0, BANK_LEN))
    if i + n <= BANK_LEN:
        return buf[i:i + n].astype(float)
    return np.concatenate([buf[i:], buf[: i + n - BANK_LEN]]).astype(float)


def fft_shape(x, gain_fn):
    """Filter x by an arbitrary magnitude response gain_fn(freqs) (e.g. vowel formants on breath noise)."""
    X = np.fft.rfft(x)
    return np.fft.irfft(X * gain_fn(np.fft.rfftfreq(len(x), 1 / SR)), len(x))


def fft_conv(x, h, cache=None):
    """Linear (zero-padded) convolution along axis 0; mono or stereo x and h. `cache` keeps h's spectrum."""
    N = len(x) + len(h) - 1
    nfft = 1 << (N - 1).bit_length()
    X = np.fft.rfft(x, nfft, axis=0)
    if cache is not None and nfft in cache:
        H = cache[nfft]
    else:
        H = np.fft.rfft(h, nfft, axis=0)
        if cache is not None:
            cache[nfft] = H
    if X.ndim < H.ndim:
        X = X[:, None]
    elif H.ndim < X.ndim:
        H = H[:, None]
    return np.fft.irfft(X * H, nfft, axis=0)[:N]


def tone_fir(lp, taps=255, order=2):
    """Linear-phase low-pass with a gentle (order×6 dB/oct) slope, unity at DC."""
    f = np.fft.rfftfreq(2048, 1 / SR)
    h = np.fft.irfft(1 / np.sqrt(1 + (f / lp) ** (2 * order)), 2048)
    h = np.roll(h, taps // 2)[:taps] * np.blackman(taps)
    return h / h.sum()


def resonances(freqs, peaks, floor=0.0):
    """Sum of resonance peaks [(Hz, gain, Q), …] evaluated at freqs (any shape)."""
    out = np.full(np.shape(freqs), floor, dtype=float)
    f = np.maximum(freqs, 1.0)
    for fc, g, q in peaks:
        out += g / (1 + (q * (f / fc - fc / f)) ** 2)
    return out


# ── randomness that moves like a human ──────────────────────────────────────

def smooth(rng, n, rate):
    """Zero-mean, unit-variance wobble of length n changing `rate` times per step (n steps)."""
    m = max(8, int(n * rate) + 4)
    pts = np.convolve(rng.standard_normal(m), np.hanning(5) / np.hanning(5).sum(), "same")
    y = np.interp(np.linspace(0, m - 3, n), np.arange(m), pts)
    s = y.std()
    return y / s if s > 0 else y


def wobble(rng, frames, hz):
    """Random wobble per frame (FRAME seconds) varying at about `hz`."""
    return smooth(rng, frames, hz * FRAME)


def frames_to_samples(x_frames, n):
    return np.interp(np.arange(n) / (SR * FRAME), np.arange(len(x_frames)), x_frames)


def steps(tj, pts, glide):
    """Piecewise-constant targets [(time s, value), …] per frame, softened over `glide` seconds."""
    times = np.array([p[0] for p in pts])
    vals = np.array([p[1] for p in pts], float)
    y = vals[np.clip(np.searchsorted(times, tj, side="right") - 1, 0, len(vals) - 1)]
    w = max(1, int(glide / FRAME))
    if w > 1:
        y = np.convolve(np.pad(y, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, "valid")
    return y


def env_adsr(n, a, d, s, release_at, r, curve=4.0):
    """Attack (s), decay (s) to sustain level, release from `release_at` (s) over r seconds."""
    t = np.arange(n) / SR
    # piecewise (same values as np.where over both branches, without computing each branch everywhere)
    ia = int(np.searchsorted(t, a, side="left"))
    e = np.empty(n)
    e[:ia] = (t[:ia] / max(a, 1e-4)) ** 0.7
    e[ia:] = s + (1 - s) * np.exp(-(t[ia:] - a) * curve / max(d, 1e-3))
    ir = int(np.searchsorted(t, release_at, side="right"))            # before this the release factor is 1
    e[ir:] *= np.clip(1 - (t[ir:] - release_at) / max(r, 1e-3), 0, 1) ** 1.6
    return e


def pan_gains(pan):
    a = (float(np.clip(pan, -1, 1)) + 1) * math.pi / 4
    return math.cos(a), math.sin(a)


# ── notes and pitch curves ──────────────────────────────────────────────────

class Note:
    __slots__ = ("t", "inst", "m", "dur", "vel", "art")

    def __init__(self, t, inst, m, dur, vel=0.8, **art):
        self.t, self.inst, self.m, self.dur, self.vel, self.art = t, inst, m, dur, vel, art


def pitch_curve(note, frames, rng, vib=(5.5, 0.0, 0.3), drift=0.0, scoop=0.0):
    """Pitch (MIDI, float) per frame: vibrato (rate Hz, depth cents, onset s), intonation drift (cents),
    an attack scoop (cents below), plus the note's ornaments:
      from=(midi), glide=(s)        portamento from the previous note
      grace=[(semitones, s), …]    grace notes before the main pitch
      trill=(semitones, rate, start_s)
      bend=[(s, cents), …]         piecewise-linear bend
    """
    t = np.arange(frames) * FRAME
    art = note.art
    c = np.zeros(frames)
    rate, depth, onset = vib
    depth = art.get("vib", depth)
    if depth:
        r = rate * (1 + 0.06 * wobble(rng, frames, 0.7))
        ramp = np.clip((t - onset) / 0.4, 0, 1)
        c += depth * ramp * np.sin(TAU * np.cumsum(r) * FRAME + rng.uniform(0, TAU))
    if drift:
        c += drift * wobble(rng, frames, 1.5)
    if scoop:
        c -= scoop * np.exp(-t / 0.05)
    if art.get("from") is not None:
        g = art.get("glide", 0.09)
        x = np.clip(t / g, 0, 1)
        c += (art["from"] - note.m) * 100 * (1 - x * x * (3 - 2 * x))
    if "grace" in art:
        t0 = 0.0
        for semis, d in art["grace"]:
            c[(t >= t0) & (t < t0 + d)] += semis * 100
            t0 += d
    if "trill" in art:
        semis, tr, start = art["trill"]
        on = t >= start
        c[on] += semis * 100 * (0.5 + 0.5 * np.tanh(4 * np.sin(TAU * tr * (t[on] - start))))
    if "bend" in art:
        pts = art["bend"]
        c += np.interp(t, [p[0] for p in pts], [p[1] for p in pts])
    return note.m + c / 100


# ── the morphing wavetable oscillator ───────────────────────────────────────

def harmonics_for(fmax, limit=18500.0):
    return int(max(1, min(TABLE // 2 - 2, limit // max(fmax, 1.0))))


def bandlimit(amps, f_frames, limit=18500.0):
    """Fade out harmonics that would land near or above `limit` Hz in each frame."""
    k = np.arange(1, amps.shape[1] + 1)
    return amps * np.clip((limit - k[None, :] * f_frames[:, None]) / 1500.0, 0, 1)


def make_tables(amps, phases):
    """(F, K) harmonic amplitudes → flat array of F wavetables (each TABLE+1 long, wrap sample appended)."""
    F, K = amps.shape
    spec = np.zeros((F, TABLE // 2 + 1), np.complex64)
    spec[:, 1:K + 1] = amps * (np.exp(1j * phases[:K]) * (TABLE / 2))[None, :]
    tab = np.fft.irfft(spec, TABLE, axis=1).astype(F32)
    return np.concatenate([tab, tab[:, :1]], 1).ravel(), F


def play_tables(tables, f):
    """Read tables (from make_tables) at per-sample frequency f, morphing frame to frame."""
    tab, F = tables
    W = TABLE + 1
    n = len(f)
    u = np.arange(n) / (SR * FRAME)
    j0 = np.minimum(u.astype(np.int64), F - 2)
    w = np.minimum(u - j0, 1.0).astype(F32)
    ph = np.cumsum(f / SR)
    ph -= np.floor(ph)
    x = ph * TABLE
    i0 = x.astype(np.int64)
    fr = (x - i0).astype(F32)
    b0, b1 = j0 * W + i0, (j0 + 1) * W + i0
    a, b, c, d = tab[b0], tab[b0 + 1], tab[b1], tab[b1 + 1]
    lo = a + (b - a) * fr
    hi = c + (d - c) * fr
    return lo + (hi - lo) * w


# ── bus helpers ─────────────────────────────────────────────────────────────

class Carry:
    """Overlap-add across bar lines for anything whose output outlasts the bar that fed it."""

    def __init__(self):
        self.tail = None

    def add(self, y, n):
        if self.tail is not None:
            if len(self.tail) > len(y):
                y = np.concatenate([y, np.zeros((len(self.tail) - len(y),) + y.shape[1:])])
            y[: len(self.tail)] += self.tail
        if len(y) < n:
            y = np.concatenate([y, np.zeros((n - len(y),) + y.shape[1:])])
        self.tail = y[n:].copy() if len(y) > n else None
        return y[:n]


class ModDelay:
    """A delay line whose length (fractional samples) changes every sample: tape wow."""

    def __init__(self, max_delay):
        self.h = np.zeros(int(max_delay) + 2)

    def run(self, x, d):
        H = len(self.h)
        xc = np.concatenate([self.h, x])
        y = np.interp(np.arange(len(x)) + H - d, np.arange(len(xc)), xc)
        self.h = xc[-H:]
        return y


class Bus:
    """A stereo buffer that grows to hold notes ringing past the bar; take(n) hands out the next bar."""

    def __init__(self):
        self.buf = np.zeros((0, 2))

    def add(self, offset, x):
        end = offset + len(x)
        if end > len(self.buf):
            grow = max(end, int(len(self.buf) * 1.5) + SR)
            self.buf = np.concatenate([self.buf, np.zeros((grow - len(self.buf), 2))])
        self.buf[offset:end] += x

    def add_mono(self, offset, x, gl, gr):
        """A mono signal at gains (gl, gr), without building a stereo copy first."""
        end = offset + len(x)
        if end > len(self.buf):
            grow = max(end, int(len(self.buf) * 1.5) + SR)
            self.buf = np.concatenate([self.buf, np.zeros((grow - len(self.buf), 2))])
        self.buf[offset:end, 0] += x * gl
        self.buf[offset:end, 1] += x * gr

    def take(self, n):
        if len(self.buf) < n:
            self.buf = np.concatenate([self.buf, np.zeros((n - len(self.buf), 2))])
        out, self.buf = self.buf[:n], self.buf[n:].copy()
        return out


class Compressor:
    """Feed-forward bus compressor with soft knee, processed per bar with its envelope carried across.
    The level detector is a one-pole smoother computed by block recursion (vectorised: the smoother over a
    block is a convolution with a decaying exponential, plus the carried state decaying into the block)."""

    def __init__(self, thresh_db=-18, ratio=2.5, attack=0.025, release=0.25, knee=6.0, makeup_db=0.0, sc_hpf=150.0):
        self.th, self.ratio, self.knee, self.makeup, self.sc_hpf = thresh_db, ratio, knee, makeup_db, sc_hpf
        self.a_att, self.a_rel = math.exp(-1 / (attack * SR)), math.exp(-1 / (release * SR))
        self.state = 0.0
        self.kern = None

    def gain(self, x):
        """x: (n, 2) → per-sample gain. RMS-ish detector with a release-speed smoother (attack handled by
        letting rises through 4x faster)."""
        n = len(x)
        # the detector listens through a high-pass (sidechain HPF, as in mastering), so the low end can be
        # big without pushing the whole mix down
        p = (fft_filter(x, self.sc_hpf, None, 2) ** 2).mean(1) if self.sc_hpf else (x ** 2).mean(1)
        a = self.a_rel
        L = min(n, int(6 / (1 - a)))
        if self.kern is None or len(self.kern) != L:
            self.kern = (1 - a) * a ** np.arange(L)
        sm = fft_conv(p, self.kern)[:n] + self.state * a ** np.arange(1, n + 1)
        fast = fft_conv(p, (1 - self.a_att) * self.a_att ** np.arange(min(n, int(6 / (1 - self.a_att)))))[:n]
        lvl = np.maximum(sm, fast * 0.5)
        self.state = float(sm[-1])
        db = 10 * np.log10(lvl + 1e-12)
        over = db - self.th
        k = self.knee
        red = np.where(over <= -k / 2, 0.0,
                       np.where(over >= k / 2, over * (1 - 1 / self.ratio),
                                (1 - 1 / self.ratio) * (over + k / 2) ** 2 / (2 * k)))
        return 10 ** ((self.makeup - red) / 20)

    def __call__(self, x):
        return x * self.gain(x)[:, None]
