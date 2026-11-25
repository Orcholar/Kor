"""The orchestra. Every pitched instrument is a `Tonal`: a spectrum per frame, played by one or more players."""

from __future__ import annotations

import math

import numpy as np

from .core import (FRAME, SR, TABLE, TAU, Note, band_noise, bandlimit, env_adsr, fft_filter, fft_shape, frames_to_samples,
                   harmonics_for, make_tables, mtof, pan_gains, pitch_curve, play_tables, resonances, smooth, steps,
                   wobble)


class Instrument:
    name = "?"
    low, high = 0, 127

    def __init__(self, rng):
        self.rng = rng
        self.phases = rng.uniform(0, TAU, TABLE // 2)
        self.phases2 = rng.uniform(0, TAU, TABLE // 2)
        self.colour = np.clip(1 + 0.35 * smooth(rng, TABLE // 2, 0.15), 0.35, 2.0)   # a second player's body

    def fit(self, m, center=None):
        center = (self.low + self.high) / 2 if center is None else center
        while m < center - 6:
            m += 12
        while m > center + 6:
            m -= 12
        while m < self.low:
            m += 12
        while m > self.high:
            m -= 12
        return m


class Tonal(Instrument):
    """Shared note renderer: pitch curve → spectrum frames → tables → players spread across the stage."""
    players = 1             # ensemble size per note
    detune = 5.0            # cents (s.d.) between players
    spread = 0.015          # onset spread (s.d., s)
    width = 0.4             # stereo spread of the players
    vib = (5.5, 0.0, 0.3)
    drift = 3.0
    scoop = 0.0
    attack, decay, sustain, release = 0.05, 0.3, 0.9, 0.2
    norm_frames = None      # normalise on these frames (plucks: the attack) instead of the mean
    jitter = 2.5            # cents of fast, cycle-to-cycle pitch irregularity
    shimmer = 0.025         # fast loudness irregularity
    living = 0.2            # slow independent wandering of each harmonic's level (fraction, log-scale)
    noise_lock = 0.7        # how much breath/bow noise pulses with the tone's own waveform

    def live(self, amps):
        """Each harmonic drifts on its own a few times a second (no real tone has a frozen spectrum)."""
        F, K = amps.shape
        Fc = max(3, int(F * FRAME * 3) + 3)
        coarse = self.rng.standard_normal((Fc, K))
        pos = np.arange(F) / max(1, F - 1) * (Fc - 1)
        i0 = np.minimum(pos.astype(int), Fc - 2)
        w = (pos - i0)[:, None]
        return amps * np.exp(self.living * (coarse[i0] * (1 - w) + coarse[i0 + 1] * w))

    def spectrum(self, note, f, tj):
        raise NotImplementedError

    def noise(self, note, n, env):
        return None

    def env(self, note, n):
        return env_adsr(n, note.art.get("attack", self.attack), self.decay, self.sustain, note.dur, self.release, 3)

    def player_mod(self, note, n, p):
        return None

    def render(self, note):
        r, art = self.rng, note.art
        P = int(art.get("players", self.players))
        spread = self.spread if P > 1 else 0.0
        total = note.dur + self.release + 0.06 + 3 * spread
        n = int(total * SR)
        F = int(total / FRAME) + 3
        tj = np.arange(F) * FRAME
        scoop = art.get("scoop", self.scoop)
        m0 = pitch_curve(note, F, r, self.vib, self.drift, scoop)
        f0 = mtof(m0)
        amps = self.spectrum(note, f0, tj)
        nf = slice(None) if self.norm_frames is None else slice(0, self.norm_frames)
        amps = amps / (np.sqrt((amps[nf] ** 2).sum(1)).mean() + 1e-9)
        K = amps.shape[1]
        if self.living:
            amps_a, amps_b = self.live(amps), self.live(amps * self.colour[None, :K])
        else:
            amps_a, amps_b = amps, amps * self.colour[None, :K]
        tabs = [make_tables(amps_a, self.phases)]
        if P > 1:
            tabs.append(make_tables(amps_b, self.phases2))
        env = self.env(note, n)
        out = np.zeros((n, 2))
        for p in range(P):
            if p == 0:
                m, d = m0, 0
            else:
                m = pitch_curve(note, F, r, self.vib, self.drift, scoop) + r.normal(0, self.detune) / 100
                d = min(n // 4, int(abs(r.normal(0, spread)) * SR))
            if self.jitter:                                      # no two cycles alike (at the frame rate:
                m = m + self.jitter / 100 * wobble(r, F, 40)     # one interpolation instead of a per-sample exp)
            y = play_tables(tabs[p % len(tabs)], frames_to_samples(mtof(m), n - d)).astype(float)
            g = 1.0
            if self.shimmer:
                g = g + self.shimmer * wobble(r, F, 45)
            if P > 1:
                g = g + 0.08 * wobble(r, F, 1.5)
            if not np.isscalar(g):
                y *= frames_to_samples(g, n - d)
            pm = self.player_mod(note, n - d, p)
            if pm is not None:
                y *= pm
            y *= env[: n - d]
            pan = ((2 * p / (P - 1) - 1) * self.width if P > 1 else 0.0) + r.normal(0, 0.05)
            gl, gr = pan_gains(pan)
            out[d:, 0] += y * gl
            out[d:, 1] += y * gr
        out *= math.sqrt(2 / P)
        nz = self.noise(note, n, env)
        if nz is not None:
            if self.noise_lock:                                  # air and rosin pulse with the vibration
                tone = out.mean(1)
                ref = np.percentile(np.abs(tone), 98) + 1e-9
                nz = nz * ((1 - self.noise_lock) + self.noise_lock * 1.6 * np.clip(np.abs(tone) / ref, 0, 1.5))
            out += nz[:, None] * 0.7
        return out * note.vel


# ── bowed strings ────────────────────────────────────────────────────────────

class Bowed(Tonal):
    """Helmholtz (sawtooth-like) string motion → bow-position notches → bow-pressure brightness → a wooden
    body whose resonances stay fixed in Hz while vibrato moves every partial across them.
    Articulations (note.art['art']): 'sus' (default), 'trem' (bowed tremolo), 'spic' (short, bitten),
    'pizz' (plucked)."""
    jitter = 4.0
    p = 1.0
    beta = 1 / 9
    body = []
    body_floor = 0.15
    bright = (1500, 5000)
    hair = (0.035, 900, 6000)
    vib = (5.5, 16, 0.25)
    drift = 4.0
    attack, release = 0.09, 0.25
    players, detune, spread, width = 1, 6.0, 0.02, 0.4

    def spectrum(self, note, f, tj):
        k = np.arange(1, harmonics_for(f.max()) + 1)
        fk = f[:, None] * k[None, :]
        art = note.art
        bite = 0.6 if art.get("art") == "spic" else 0.35
        press = note.vel * (0.75 + 0.1 * wobble(self.rng, len(f), 0.8)) + bite * np.exp(-tj / 0.06)
        if "swell" in art:
            press *= 0.55 + 0.45 * np.clip(tj / max(note.dur * art["swell"], 0.1), 0, 1)
        press = np.clip(press, 0.05, 1.2)
        B = self.bright[0] + (self.bright[1] - self.bright[0]) * press
        beta = self.beta
        if art.get("tasto"):                 # bowing over the fingerboard: soft, veiled, few upper partials
            B = B * 0.45
            beta = 1 / 4.5
        src = k ** -self.p * (0.3 + 0.7 * np.abs(np.sin(np.pi * k * beta)))
        amps = src[None, :] * np.exp(-fk / B[:, None]) * resonances(fk, self.body, self.body_floor)
        return bandlimit(amps, f)

    def env(self, note, n):
        a = note.art.get("art")
        if a == "spic":
            t = np.arange(n) / SR
            e = (1 - np.exp(-t / 0.006)) * (0.25 + 0.75 * np.exp(-t / 0.07))
            return e * np.clip(1 - (t - note.dur) / 0.08, 0, 1)
        return super().env(note, n)

    def player_mod(self, note, n, p):
        if note.art.get("art") == "trem":
            t = np.arange(n) / SR
            rate = self.rng.uniform(11, 16)
            return 0.45 + 0.55 * np.abs(np.sin(np.pi * rate * t + self.rng.uniform(0, TAU))) ** 0.7
        return None

    def noise(self, note, n, env):
        level, lo, hi = self.hair
        if note.art.get("art") in ("trem", "spic"):
            level *= 2.0
        if note.art.get("tasto"):
            level *= 1.6
            hi = min(hi, 4500)
        x = band_noise(self.rng, n, lo, hi)
        return x * level / (x.std() + 1e-9) * (0.6 + 1.6 * np.exp(-np.arange(n) / (SR * 0.07))) * env

    def render(self, note):
        if note.art.get("art") == "pizz":
            return pluck_render(self, note, self.body, p=0.28, q=1.3, tau1=0.9 if self.low > 40 else 1.4,
                                damp=0.3, floor=0.15, bright=0.7)
        return super().render(note)


class Violins(Bowed):
    name, low, high = "violins", 55, 98
    body = [(280, 0.7, 5), (460, 1.0, 6), (530, 0.9, 7), (700, 0.5, 5), (1000, 0.4, 4), (2700, 0.9, 1.6),
            (4300, 0.3, 2)]
    bright = (2500, 7500)
    hair = (0.03, 1500, 8000)
    vib = (5.8, 18, 0.2)
    players, width = 6, 0.55


class Violas(Bowed):
    name, low, high = "violas", 48, 84
    body = [(230, 0.8, 5), (380, 1.0, 6), (440, 0.9, 7), (600, 0.5, 5), (900, 0.4, 4), (2200, 0.8, 1.6)]
    bright = (2000, 6000)
    vib = (5.6, 16, 0.22)
    players, width = 4, 0.4


class Cellos(Bowed):
    name, low, high = "cellos", 36, 76
    body = [(98, 0.8, 4), (196, 1.0, 5), (290, 0.7, 6), (410, 0.8, 7), (580, 0.5, 6), (820, 0.45, 5),
            (1150, 0.5, 4), (1700, 0.55, 2.5), (2600, 0.25, 2)]
    bright = (1400, 4600)
    vib = (5.6, 18, 0.22)
    players, width = 4, 0.4


class Basses(Bowed):
    name, low, high = "basses", 28, 60
    body = [(60, 0.9, 4), (115, 1.0, 5), (180, 0.7, 6), (260, 0.7, 6), (380, 0.5, 5), (600, 0.35, 4),
            (950, 0.35, 3), (1500, 0.2, 2)]
    bright = (900, 2800)
    hair = (0.03, 500, 4000)
    vib = (5.0, 10, 0.3)
    attack, release = 0.1, 0.3
    players, width = 3, 0.3


class Octobass(Bowed):
    """The three-metre bass: fundamentals at 30–50 Hz under a growl of harmonics."""
    name, low, high = "octobass", 21, 43
    body = [(38, 1.0, 3), (62, 1.0, 3), (95, 0.8, 4), (140, 0.6, 4), (210, 0.45, 3), (330, 0.3, 3)]
    body_floor = 0.15
    beta = 1 / 4.5
    bright = (350, 1100)
    hair = (0.03, 150, 2000)
    vib = (4.0, 6, 0.6)
    drift = 2.5
    attack, release = 0.6, 0.9


class MorinKhuur(Bowed):
    """Mongolian horsehead fiddle: horsehair strings over a skin-and-wood box. Nasal, breathy, buzzy."""
    name, low, high = "morin khuur", 50, 84
    p, beta = 0.85, 1 / 7
    body = [(260, 0.6, 3), (480, 1.0, 5), (950, 0.8, 4), (1250, 0.9, 5), (2300, 0.7, 3), (3400, 0.35, 2)]
    body_floor = 0.08
    bright = (2000, 6500)
    hair = (0.07, 1400, 8000)
    vib = (5.8, 26, 0.18)
    drift = 6.0
    attack = 0.07


class Tagelharpa(Bowed):
    """Nordic bowed lyre: horsehair over a hollowed box, raspy and dark, usually with an open drone string."""
    name, low, high = "tagelharpa", 48, 79
    p, beta = 0.8, 1 / 6
    body = [(220, 0.8, 3), (450, 1.0, 4), (900, 0.7, 3), (1900, 0.55, 2), (3200, 0.25, 2)]
    body_floor = 0.1
    bright = (1500, 4500)
    hair = (0.1, 900, 7000)
    vib = (5.2, 10, 0.3)
    drift = 5.0
    attack = 0.1


class HurdyGurdy(Bowed):
    """A wheel bows the strings: perfectly steady, nasal and bright, no vibrato; keys change pitch abruptly.
    art['part']: 'melody' (two chanterelles in unison) or 'drone'."""
    name, low, high = "hurdy-gurdy", 43, 84
    p, beta = 0.75, 1 / 10
    body = [(300, 0.6, 3), (700, 1.0, 4), (1500, 0.8, 3), (3000, 0.6, 2)]
    body_floor = 0.12
    bright = (3000, 8000)
    hair = (0.05, 2000, 9000)
    vib = (6.0, 0.0, 0.3)
    drift = 1.5
    attack, release = 0.03, 0.12
    players, detune, spread, width = 2, 3.0, 0.002, 0.15


class HurdyBuzz(Tonal):
    """The trompette: the wheel's rhythmic strokes make the buzzing bridge rattle on the drone pitch.
    art['strokes'] = [(time s, strength)]."""
    name, low, high = "hurdy-gurdy buzz", 43, 62
    vib = (6, 0, 0)
    drift = 1.0

    def spectrum(self, note, f, tj):
        k = np.arange(1, harmonics_for(f.max(), 9000) + 1)
        fk = f[:, None] * k[None, :]
        return bandlimit((k ** -0.3)[None, :] * resonances(fk, [(900, 1.0, 3), (2300, 0.9, 3)], 0.1), f, 9000)

    def env(self, note, n):
        e = np.zeros(n)
        t = np.arange(n) / SR
        for t0, s in note.art.get("strokes", [(0, 1.0)]):
            i = int(t0 * SR)
            if i < n:
                tt = t[: n - i]
                e[i:] += s * (1 - np.exp(-tt / 0.004)) * np.exp(-tt / 0.11)
        return np.tanh(1.3 * e) * np.clip(1 - (t - note.dur) / 0.1, 0, 1)


# ── winds ────────────────────────────────────────────────────────────────────

class Wind(Tonal):
    """Flute family: a few harmonics balanced by breath pressure, breath noise strongest as the note speaks,
    a 'chiff' of the second harmonic, vibrato in pitch and air."""
    jitter = 5.0
    prof = [1, 0.3, 0.12, 0.05, 0.025, 0.012]
    soft_tilt = 0.5
    breath = (0.06, 1800, 9000)
    chiff = 0.5
    vib = (5.0, 12, 0.3)
    drift = 4.0
    attack, release = 0.05, 0.12

    def spectrum(self, note, f, tj):
        prof = np.asarray(self.prof, float)
        K = min(len(prof), harmonics_for(f.max()))
        k = np.arange(1, K + 1)
        dyn = np.clip(note.vel * (0.85 + 0.12 * wobble(self.rng, len(f), 1.2)), 0.05, 1)
        amps = prof[None, :K] * (dyn[:, None] ** (self.soft_tilt * (k[None, :] - 1)))
        if self.chiff and K > 1:
            amps[:, 1] += self.chiff * np.exp(-tj / 0.035)
        return bandlimit(amps, f)

    def player_mod(self, note, n, p):
        return 1 + 0.03 * smooth(self.rng, n, 9 / SR)

    def noise(self, note, n, env):
        level, lo, hi = self.breath
        x = band_noise(self.rng, n, lo, hi)
        return x * level / (x.std() + 1e-9) * (0.7 + 2.5 * np.exp(-np.arange(n) / (SR * 0.05))) * env


class Flute(Wind):
    name, low, high = "flute", 60, 93


class WillowFlute(Wind):
    """Overtone flute without finger holes (seljefløyte): airy, hollow, odd harmonics, lots of breath."""
    name, low, high = "willow flute", 62, 88
    prof = [1, 0.08, 0.3, 0.04, 0.12, 0.02, 0.05]
    breath = (0.12, 900, 7000)
    chiff = 0.2
    vib = (4.6, 8, 0.4)


class Ocarina(Wind):
    name, low, high = "ocarina", 67, 89
    prof = [1, 0.04, 0.015]
    soft_tilt = 0.2
    breath = (0.04, 600, 4500)
    chiff = 0.12
    vib = (4.5, 7, 0.4)
    attack = 0.07


class Ney(Wind):
    """End-blown reed flute: as much breath as tone, notes slid into."""
    name, low, high = "ney", 57, 86
    prof = [1, 0.45, 0.12, 0.06, 0.03]
    soft_tilt = 0.7
    breath = (0.16, 500, 8000)
    chiff = 0.25
    vib = (4.6, 22, 0.35)
    drift = 6.0
    attack = 0.09
    scoop = 60.0


# ── reeds and brass ──────────────────────────────────────────────────────────

class Blown(Tonal):
    """Reeds and lip-reeds: a harmonic recipe per instrument whose brightness rises with dynamics, a tongued
    attack that overshoots in brightness, reed/lip noise."""
    jitter = 5.0
    vib = (5.0, 0.0, 0.5)
    drift = 3.0
    attack, release = 0.05, 0.15
    buzz = (0.02, 300, 3000)
    growl = 0.0

    def dyn(self, note, tj):
        d = note.vel * (0.82 + 0.08 * wobble(self.rng, len(tj), 0.8)) + 0.25 * np.exp(-tj / 0.05)
        if "swell" in note.art:
            d *= 0.45 + 0.55 * np.clip(tj / max(note.dur * note.art["swell"], 0.1), 0, 1)
        return np.clip(d, 0.05, 1.2)

    def recipe(self, k, fk, dyn):
        raise NotImplementedError

    def spectrum(self, note, f, tj):
        k = np.arange(1, harmonics_for(f.max(), 10000) + 1)
        fk = f[:, None] * k[None, :]
        return bandlimit(self.recipe(k[None, :], fk, self.dyn(note, tj)[:, None]), f, 10000)

    def player_mod(self, note, n, p):
        if self.growl:
            return 1 + self.growl * smooth(self.rng, n, 28 / SR)
        return None

    def noise(self, note, n, env):
        level, lo, hi = self.buzz
        x = band_noise(self.rng, n, lo, hi)
        return x * level / (x.std() + 1e-9) * (0.5 + 2.0 * np.exp(-np.arange(n) / (SR * 0.04))) * env


class ContrabassClarinet(Blown):
    """Played softly in its lowest register: a dark, velvet, breathy tone. Odd harmonics only lean a little
    above the even ones (it is a cylinder, but not a square wave), and the tone-hole cutoff sits near
    400 Hz when soft, opening up only when pushed."""
    name, low, high = "contrabass clarinet", 26, 62
    attack, release = 0.14, 0.3
    buzz = (0.05, 250, 2500)
    jitter, living = 3.0, 0.25

    def recipe(self, k, fk, dyn):
        a = np.where(k % 2 == 1, 1.0, 0.35 + 0.4 * dyn) / k ** 1.25
        return a / (1 + (fk / (230 + 1100 * dyn ** 1.7)) ** 4)


class Serpent(Blown):
    """Contrabass serpent: lip-buzzed leather-wrapped wood. A fuzzy formant near 350 Hz, brassy when pushed,
    a growl in the lips and wandering intonation."""
    name, low, high = "contrabass serpent", 26, 58
    drift, scoop, attack, growl = 7.0, 30.0, 0.15, 0.03
    release = 0.35
    buzz = (0.05, 200, 2200)
    jitter, living = 4.0, 0.3

    def recipe(self, k, fk, dyn):
        bump = resonances(fk, [(290, 1.0, 1.2), (750, 0.3, 1.5)], 0.3)
        return bump * k ** -0.9 / (1 + (fk / (280 + 900 * dyn ** 2)) ** 3)


class Brass(Blown):
    """Brass section: the spectral slope flattens as the players push (dark at pp, blazing at ff), a bell
    resonance, a cutoff that rises with dynamics, a scoop and brightness overshoot on the attack."""
    slope = (3.0, 1.0)
    bell = []
    cutoff = (800, 3000)
    players, detune, spread, width = 3, 6.0, 0.018, 0.35
    vib = (5.0, 4, 0.5)
    scoop, attack, release = 25.0, 0.045, 0.2
    buzz = (0.015, 300, 3500)

    def recipe(self, k, fk, dyn):
        alpha = self.slope[0] + (self.slope[1] - self.slope[0]) * dyn
        c = self.cutoff[0] + (self.cutoff[1] - self.cutoff[0]) * dyn ** 1.5
        return k ** -alpha * resonances(fk, self.bell, 0.35) / (1 + (fk / c) ** 3)


class Horns(Brass):
    name, low, high = "horns", 41, 77
    slope, cutoff = (3.0, 1.2), (700, 2400)
    bell = [(380, 1.0, 1.4), (1100, 0.45, 2)]
    players, width = 4, 0.4


class Trombones(Brass):
    name, low, high = "trombones", 34, 70
    slope, cutoff = (2.7, 0.7), (900, 4500)
    bell = [(480, 1.0, 1.3), (1300, 0.6, 1.8)]


class Tuba(Brass):
    name, low, high = "tuba", 24, 55
    slope, cutoff = (2.4, 1.0), (380, 1500)
    bell = [(230, 1.0, 1.3), (700, 0.4, 2)]
    players, width = 1, 0.0


# ── keys ─────────────────────────────────────────────────────────────────────

class Organ(Tonal):
    """Pipe organ: 16', 8', 4', 2 2/3', 2' ranks and a mixture, each a pipe with a few harmonics of its
    own; pipe speech ('chiff') on the attack, wind noise, no vibrato. Rendered from the 16' fundamental."""
    name, low, high = "organ", 36, 84
    vib, drift = (6, 0, 0), 0.4
    attack, release = 0.06, 0.35
    players, detune, spread, width = 2, 2.0, 0.003, 0.6
    RANKS = [(1, 0.45), (2, 1.0), (4, 0.55), (6, 0.22), (8, 0.3), (12, 0.12), (16, 0.1)]

    def render(self, note):
        n2 = Note(note.t, note.inst, note.m - 12, note.dur, note.vel, **note.art)
        return super().render(n2)

    def spectrum(self, note, f, tj):
        K = harmonics_for(f.max(), 12000)
        a = np.zeros(K)
        for r, w in self.RANKS:
            for j in range(1, 6):
                if r * j <= K:
                    a[r * j - 1] += w / j ** 2.2
        amps = np.repeat(a[None, :], len(f), 0)
        if K > 4:
            amps[:, 3] += 0.6 * np.exp(-tj / 0.03)                       # chiff
        return bandlimit(amps, f, 12000)

    def noise(self, note, n, env):
        x = band_noise(self.rng, n, 500, 4000)
        return x * 0.012 / (x.std() + 1e-9) * env


# ── plucked strings ──────────────────────────────────────────────────────────

def pluck_spectrum(f, tj, note, body, p, q, tau1, damp, floor, bright, ring, limit=14000):
    """Partial k starts at |sin(πkp)|/k^q (pluck position, finger or plectrum), decays with its own time
    constant (higher partials die faster), through a body; damped after `ring` seconds."""
    k = np.arange(1, harmonics_for(f.max(), limit) + 1)
    fk = f[:, None] * k[None, :]
    hard = np.clip(note.vel * bright, 0.1, 1.2)
    src = (0.08 + np.abs(np.sin(np.pi * k * p))) / k ** (q - 0.35 * hard)
    t1 = tau1 * np.clip((220 / f[0]) ** 0.45, 0.35, 2.2)
    tau = t1 / (1 + 0.9 * (fk / 1000) ** 1.2)
    amps = src[None, :] * np.exp(-tj[:, None] / tau) * resonances(fk, body, floor)
    off = tj >= ring
    amps[off] *= np.exp(-(tj[off] - ring) / max(damp / 4, 0.01))[:, None]
    return bandlimit(amps, f, limit)


class Plucked(Tonal):
    body = []
    p, q, tau1, damp, floor = 0.3, 1.5, 1.2, 0.2, 0.2
    bright = 1.0
    ring_min = 0.0
    courses = ()                 # extra strings: (cents, gain)
    twang = 0.0
    attack_noise = (0.06, 1500, 8000)
    norm_frames = 3
    vib = (5, 0, 0.3)
    drift = 0.0
    release = 0.0
    jitter, shimmer, living = 0.8, 0.01, 0.12

    def ring(self, note):
        return max(note.dur, self.ring_min)

    def spectrum(self, note, f, tj):
        if self.twang:
            f = f * 2 ** (self.twang / 1200 * np.exp(-tj / 0.04))
        return pluck_spectrum(f, tj, note, self.body, self.p, self.q, self.tau1, self.damp, self.floor,
                              note.art.get("bright", self.bright), note.art["_ring"])

    def env(self, note, n):
        return np.minimum(np.arange(n) / (SR * 0.0015), 1)

    def render(self, note):
        ring = self.ring(note)
        art = dict(note.art, _ring=ring)
        n2 = Note(note.t, note.inst, note.m, ring + self.damp, note.vel, **art)
        out = super().render(n2)
        for cents, g in self.courses:                                    # doubled / octave strings
            n3 = Note(note.t, note.inst, note.m + cents / 100, n2.dur, note.vel * g, **art)
            o = super().render(n3)
            out[: len(o)] += o[: len(out)]
        out /= 1 + sum(g for _, g in self.courses)
        al, lo, hi = self.attack_noise
        m = min(len(out), int(0.05 * SR))
        nz = band_noise(self.rng, m, lo, hi)
        nz *= al * note.vel / (nz.std() + 1e-9) * np.exp(-np.arange(m) / (SR * 0.006))
        out[:m] += nz[:, None] * 0.7
        return out


def pluck_render(inst, note, body, p, q, tau1, damp, floor, bright):
    """Pizzicato for a bowed section: the section's body, plucked, several players."""
    P = int(note.art.get("players", inst.players))
    out = None
    for i in range(P):
        f = Note(note.t, note.inst, note.m + inst.rng.normal(0, inst.detune) / 100, note.dur, note.vel)
        n = int((note.dur + damp + 0.05) * SR)
        F = int(n / SR / FRAME) + 3
        tj = np.arange(F) * FRAME
        ff = mtof(np.full(F, f.m))
        amps = pluck_spectrum(ff, tj, f, body, p, q, tau1, damp, floor, bright, note.dur)
        amps /= np.sqrt((amps[:3] ** 2).sum(1)).mean() + 1e-9
        y = play_tables(make_tables(amps, inst.phases), frames_to_samples(ff, n)).astype(float)
        y *= np.minimum(np.arange(n) / (SR * 0.0015), 1)
        d = int(abs(inst.rng.normal(0, 0.012)) * SR) if i else 0
        gl, gr = pan_gains(((2 * i / (P - 1) - 1) * inst.width) if P > 1 else 0)
        if out is None:
            out = np.zeros((n + int(0.05 * SR), 2))
        out[d:d + n, 0] += y * gl
        out[d:d + n, 1] += y * gr
    return out * math.sqrt(2 / P) * note.vel


class Harp(Plucked):
    name, low, high = "harp", 36, 96
    body = [(180, 0.6, 2), (420, 0.8, 2.5), (900, 0.6, 2), (2000, 0.35, 1.5)]
    p, q, tau1, damp, floor = 0.46, 1.75, 2.6, 0.6, 0.2
    ring_min = 1.6
    attack_noise = (0.02, 800, 5000)


class Lyre(Plucked):
    """Nordic plucked lyre: gut strings on a small hollow body, warm, short sustain."""
    name, low, high = "lyre", 48, 79
    body = [(200, 0.8, 2.5), (480, 1.0, 3), (1100, 0.6, 2.5), (2400, 0.3, 2)]
    p, q, tau1, damp, floor = 0.25, 1.6, 1.1, 0.3, 0.18
    ring_min = 0.8
    attack_noise = (0.05, 1000, 6000)


class Yatga(Plucked):
    name, low, high = "yatga", 50, 91
    body = [(300, 0.7, 2), (750, 0.9, 3), (1600, 0.7, 2.5), (3200, 0.4, 2)]
    p, q, tau1, damp = 0.18, 1.45, 1.6, 0.3
    courses = ((6, 0.35),)
    twang = 6
    ring_min = 0.9
    vib = (5.5, 0, 0.3)
    attack_noise = (0.05, 2000, 9000)


class Dombra(Plucked):
    name, low, high = "dombra", 45, 76
    body = [(240, 0.8, 3), (520, 1.0, 3.5), (1100, 0.7, 3), (2400, 0.35, 2)]
    p, q, tau1, damp, floor = 0.2, 1.5, 0.9, 0.09, 0.15
    attack_noise = (0.08, 1200, 7000)


class Saz(Plucked):
    name, low, high = "saz", 52, 86
    body = [(280, 0.7, 2.5), (600, 0.9, 3), (1300, 0.8, 3), (2800, 0.6, 2), (5000, 0.3, 2)]
    p, q, tau1, damp = 0.1, 1.25, 1.5, 0.15
    courses = ((4, 0.7), (-3, 0.5), (1203, 0.35))
    twang = 8
    attack_noise = (0.09, 2500, 10000)


# ── voices ───────────────────────────────────────────────────────────────────

VOWELS_M = {"a": [(730, 1.0, 9), (1090, 0.5, 11), (2440, 0.2, 20), (2900, 0.12, 20)],
            "o": [(570, 1.0, 8), (840, 0.55, 10), (2410, 0.12, 20), (2900, 0.08, 20)],
            "u": [(300, 1.0, 6), (870, 0.3, 9), (2240, 0.06, 20)],
            "e": [(530, 1.0, 8), (1840, 0.45, 15), (2480, 0.25, 20), (2950, 0.12, 20)],
            "i": [(270, 1.0, 6), (2290, 0.3, 18), (3010, 0.2, 20)],
            "ö": [(420, 1.0, 7), (1350, 0.45, 12), (2350, 0.15, 20)],
            "m": [(250, 1.0, 5), (1100, 0.03, 8), (2300, 0.01, 10)]}
VOWELS_F = {"a": [(850, 1.0, 9), (1220, 0.5, 11), (2810, 0.2, 20)],
            "o": [(590, 1.0, 8), (920, 0.5, 10), (2710, 0.1, 20)],
            "u": [(370, 1.0, 6), (950, 0.3, 9), (2670, 0.05, 20)],
            "e": [(600, 1.0, 8), (2330, 0.4, 15), (2990, 0.2, 20)],
            "i": [(310, 1.0, 6), (2790, 0.3, 18), (3310, 0.2, 20)],
            "m": [(300, 1.0, 5), (1300, 0.03, 8), (2600, 0.01, 10)]}


def vowel_track(art, tj, dur, table):
    """Formant response per frame for a vowel or a vowel sequence morphing over the note."""
    vs = art.get("vowels") or [art.get("vowel", "a")]
    pos = np.clip(tj / max(dur, 0.1), 0, 1) * (len(vs) - 1)
    return vs, pos


class Choir(Tonal):
    """A choir section: a glottal source that brightens with effort, vowel formants (male or female),
    breath shaped by the same formants, wide slow vibrato, singers spread in pitch, time and space.
    art['vowel'] or art['vowels'] (a sequence morphing over the note)."""
    jitter = 9.0
    female = False
    players, detune, spread, width = 5, 10.0, 0.035, 0.5
    vib = (5.2, 26, 0.3)
    drift = 6.0
    attack, decay, sustain, release = 0.18, 0.4, 0.92, 0.35
    scoop = 15.0

    def spectrum(self, note, f, tj):
        table = VOWELS_F if self.female else VOWELS_M
        k = np.arange(1, harmonics_for(f.max(), 9000) + 1)
        fk = f[:, None] * k[None, :]
        dyn = np.clip(note.vel * (0.85 + 0.1 * wobble(self.rng, len(f), 0.6)), 0.05, 1.0)
        src = k[None, :] ** -(1.6 - 0.6 * dyn[:, None])
        vs, pos = vowel_track(note.art, tj, note.dur, table)
        tract = np.zeros_like(fk)
        for i, v in enumerate(vs):
            w = np.clip(1 - np.abs(pos - i), 0, 1)[:, None]
            if w.any():
                tract += w * resonances(fk, table[v], 0.02)
        return bandlimit(src * tract, f, 9000)

    def noise(self, note, n, env):
        table = VOWELS_F if self.female else VOWELS_M
        v = (note.art.get("vowels") or [note.art.get("vowel", "a")])[0]
        x = band_noise(self.rng, n, shape=lambda fr: resonances(fr, table[v], 0.02) * (fr > 400),
                       key=("choir", self.female, v))
        return x * 0.05 / (x.std() + 1e-9) * env


class ChoirBass(Choir):
    name, low, high = "choir basses", 36, 62


class ChoirTenor(Choir):
    name, low, high = "choir tenors", 48, 69


class ChoirAlto(Choir):
    name, low, high = "choir altos", 53, 76
    female = True


class ChoirSoprano(Choir):
    name, low, high = "choir sopranos", 60, 84
    female = True
    vib = (5.4, 30, 0.3)


class ThroatSinger(Tonal):
    """Tuvan / Mongolian throat singing. One note is one breath on a drone pitch.
      khoomei: pressed voice with a soft, buzzy overtone resonance
      sygyt:   the overtone sharpened to a whistle that plays a melody on the drone's harmonics
               (art['harmonics'] = [(time s, harmonic number), …])
      kargyraa: very low growl, the ventricular folds at half the voice's rate (period doubling)."""
    jitter = 8.0
    name, low, high = "throat singer", 33, 55
    vib = (5.2, 6, 0.6)
    drift = 4.0
    scoop = 35.0
    attack, decay, sustain, release = 0.25, 0.4, 0.9, 0.35

    def render(self, note):
        if note.art.get("style") == "kargyraa":
            note = Note(note.t, note.inst, note.m - 12, note.dur, note.vel, **note.art)
        return super().render(note)

    def spectrum(self, note, f, tj):
        style = note.art.get("style", "khoomei")
        k = np.arange(1, harmonics_for(f.max(), 7000) + 1)
        fk = f[:, None] * k[None, :]
        src = k ** -1.05
        if style == "kargyraa":
            src = np.where(k % 2 == 1, 0.55, 1.0) * (k / 2.0) ** -1.0
        vs, pos = vowel_track(note.art, tj, note.dur, VOWELS_M)
        tract = np.zeros_like(fk)
        for i, v in enumerate(vs):
            w = np.clip(1 - np.abs(pos - i), 0, 1)[:, None]
            if w.any():
                tract += w * resonances(fk, VOWELS_M[v], 0.03)
        amps = src[None, :] * tract
        if style in ("khoomei", "sygyt"):
            base = f / 1.0
            fot = steps(tj, note.art.get("harmonics", [(0, 8)]), 0.05) * base
            q, g = (55, 9.0) if style == "sygyt" else (14, 2.5)
            peak = 1 / (1 + (q * (fk / fot[:, None] - fot[:, None] / fk)) ** 2)
            amps = amps * (0.5 if style == "sygyt" else 1.0) + src[None, :] * g * peak
        return bandlimit(amps, f, 7000)

    def player_mod(self, note, n, p):
        g = 1 + 0.05 * smooth(self.rng, n, 7 / SR)
        if note.art.get("style") == "kargyraa":
            g *= 1 + 0.12 * smooth(self.rng, n, 25 / SR)
        return g

    def noise(self, note, n, env):
        x = band_noise(self.rng, n, 900, 6000)
        return x * 0.02 / (x.std() + 1e-9) * env


class JawHarp(Tonal):
    """Khomus / temir komuz: one buzzing drone; the mouth is a moving resonance picking out harmonics.
    art['plucks'] = [(time s, strength)], art['mouth'] = [(time s, harmonic number)]."""
    name, low, high = "jaw harp", 40, 55
    vib = (5, 0, 0)
    drift = 3.0

    def spectrum(self, note, f, tj):
        k = np.arange(1, harmonics_for(f.max(), 6000) + 1)
        fk = f[:, None] * k[None, :]
        fm = steps(tj, note.art.get("mouth", [(0, 6)]), 0.07) * f
        reso = 6.0 / (1 + (9 * (fk / fm[:, None] - fm[:, None] / fk)) ** 2)
        return bandlimit((k ** -0.55)[None, :] * (0.35 + reso + resonances(fk, [(1800, 0.6, 3)], 0)), f, 6000)

    def env(self, note, n):
        e = np.zeros(n)
        t = np.arange(n) / SR
        for t0, s in note.art.get("plucks", [(0, 1.0)]):
            i = int(t0 * SR)
            if i < n:
                tt = t[: n - i]
                e[i:] += s * (1 - np.exp(-tt / 0.002)) * np.exp(-tt / 0.32)
        return np.tanh(1.2 * e) * np.clip(1 - (t - note.dur) / 0.3, 0, 1)


# ── percussion ───────────────────────────────────────────────────────────────

def modes(f1, ratios, amps, decays, dur, rng, drop=0.0, drop_t=0.03):
    t = np.arange(int(dur * SR)) / SR
    bend = 1 + drop * np.exp(-t / drop_t)
    out = np.zeros_like(t)
    for rt, a, d in zip(ratios, amps, decays):
        out += a * np.sin(TAU * np.cumsum(f1 * rt * bend) / SR + rng.uniform(0, TAU)) * np.exp(-t / d)
    return out


def burst(rng, dur, lo, hi, decay, attack=0.0005):
    t = np.arange(int(dur * SR)) / SR
    x = fft_filter(rng.standard_normal(len(t)), lo, hi)
    return x / (np.abs(x).max() + 1e-9) * (1 - np.exp(-t / attack)) * np.exp(-t / decay)


def mix_at(*parts):
    out = np.zeros(max(len(p) for p in parts))
    for p in parts:
        out[: len(p)] += p
    return out


def norm(x, peak=1.0):
    return x * (peak / (np.abs(x).max() + 1e-12))


MEMBRANE = [1.0, 1.59, 2.14, 2.30, 2.65, 2.92, 3.16, 3.50]


class Drums(Instrument):
    """Every drum is rendered a few times up front (round robin); hits pick a variant."""
    name = "percussion"

    def __init__(self, rng):
        super().__init__(rng)
        r, M = rng, MEMBRANE
        self.kit = {}

        def make(name, fn, n=3):
            self.kit[name] = [norm(fn()) for _ in range(n)]

        def taiko(f_lo, f_hi, dec):
            def one():
                f = r.uniform(f_lo, f_hi)
                hits = [mix_at(modes(f * r.uniform(0.98, 1.02), M, [1, .5, .35, .3, .2, .15, .1, .08],
                                     [dec, dec * .55, dec * .4, dec * .35, dec * .25, .12, .1, .08], dec * 2.2, r,
                                     drop=0.1, drop_t=0.05),
                               burst(r, 0.08, 40, 1200, 0.02) * 0.6) for _ in range(3)]   # three players
                out = np.zeros(max(len(h) for h in hits) + 1400)
                for k, h in enumerate(hits):
                    d = min(1300, int(abs(r.normal(0, 0.006)) * SR)) if k else 0   # players a few ms apart
                    out[d:d + len(h)] += h * r.uniform(0.8, 1.0)
                return out
            return one

        make("taiko", taiko(48, 56, 0.75))
        make("taiko_mid", taiko(95, 110, 0.4))
        make("taiko_rim", lambda: mix_at(burst(r, 0.08, 1500, 6000, 0.012),
                                          modes(r.uniform(900, 1000), [1, 1.7], [.5, .3], [.03, .02], 0.1, r)))
        make("shaman", lambda: mix_at(
            modes(r.uniform(62, 70), M, [1, .5, .35, .3, .2, .15, .1, .08], [.55, .3, .22, .2, .15, .12, .1, .08],
                  1.2, r, drop=0.09),
            burst(r, 0.05, 40, 900, 0.012) * 0.5, self._jingle(r, 0.35, 0.18)))
        make("frame", lambda: mix_at(
            modes(r.uniform(70, 80), M, [1, .4, .25, .2, .1, .08, .05, .03], [.45, .25, .18, .15, .12, .1, .08, .06],
                  1.0, r, drop=0.05),
            burst(r, 0.04, 60, 1500, 0.01) * 0.4))
        make("frame_rim", lambda: mix_at(
            modes(r.uniform(300, 340), M[:5], [1, .7, .5, .4, .3], [.08, .06, .05, .04, .03], 0.3, r),
            burst(r, 0.03, 2000, 8000, 0.006) * 0.5))
        make("hoof", lambda: mix_at(modes(r.uniform(700, 820), [1, 1.85], [1, .6], [.025, .018], 0.08, r),
                                    burst(r, 0.02, 1500, 6000, 0.003) * 0.6), n=4)

        def rattle():
            """Bones and seeds in a gourd: a burst of tiny clicks that thins out."""
            n = int(0.12 * SR)
            out = np.zeros(n)
            for _ in range(int(r.integers(18, 34))):
                i = int(r.exponential(0.022) * SR)
                if i < n - 300:
                    g = burst(r, 0.006, 2500, 9000, 0.0012) * r.uniform(0.3, 1.0)
                    out[i:i + len(g)] += g[: n - i]
            return mix_at(out, burst(r, 0.1, 3000, 8000, 0.03) * 0.15)
        make("rattle", rattle, n=5)
        make("stick", lambda: mix_at(modes(r.uniform(1150, 1300), [1, 2.31, 3.6], [1, .5, .25], [.03, .02, .012],
                                           0.08, r), burst(r, 0.01, 2000, 9000, 0.002) * 0.5), n=4)

        # ── Asian percussion ──
        def gong(f, ratios, amps, decays, dur, bend=0.0, bend_t=0.5, beat=0.0, strike=0.3):
            """Metal: inharmonic modes; `bend` glides the pitch (opera gongs), `beat` doubles each mode slightly
            detuned (the slow shimmer of big gongs and bowls)."""
            t = np.arange(int(dur * SR)) / SR
            g = 1 + bend * (1 - np.exp(-t / bend_t))
            out = np.zeros_like(t)
            for rt, a, d in zip(ratios, amps, decays):
                for det in ((1.0, 1.0 + beat) if beat else (1.0,)):
                    out += a * np.sin(TAU * np.cumsum(f * rt * det * g) / SR + r.uniform(0, TAU)) * np.exp(-t / d)
            return mix_at(out, burst(r, 0.02, 1000, 9000, 0.004) * strike)

        # Japan: shime-daiko (small, tight, high), atarigane (hand gong; open / damped), hyoshigi (clappers)
        make("shime", lambda: mix_at(modes(r.uniform(320, 360), M, [1, .6, .45, .4, .3, .2, .15, .1],
                                           [.09, .06, .05, .045, .04, .03, .025, .02], 0.25, r, drop=0.04, drop_t=0.01),
                                     burst(r, 0.03, 1500, 8000, 0.004) * 0.7), n=4)
        make("kane", lambda: gong(r.uniform(1450, 1650), [1, 2.12, 3.68, 5.3], [1, .6, .4, .25], [.35, .25, .15, .1],
                                  0.6, strike=0.5), n=3)
        make("kane_d", lambda: gong(r.uniform(1450, 1650), [1, 2.12, 3.68, 5.3], [1, .6, .4, .25], [.05, .04, .03, .02],
                                    0.12, strike=0.6), n=3)
        make("hyoshigi", lambda: mix_at(modes(r.uniform(1900, 2100), [1, 2.6, 4.3], [1, .5, .3], [.03, .018, .01],
                                              0.1, r), burst(r, 0.01, 2500, 10000, 0.0015) * 0.8), n=3)
        # Korea: janggu (kung = the deep hand side, deok = the stick on the tight side), kkwaenggwari, jing
        make("kung", lambda: mix_at(modes(r.uniform(95, 110), M, [1, .45, .3, .25, .15, .1, .08, .05],
                                          [.35, .2, .15, .12, .1, .08, .06, .05], 0.8, r, drop=0.06),
                                    burst(r, 0.03, 80, 1200, 0.008) * 0.3), n=3)
        make("deok", lambda: mix_at(modes(r.uniform(380, 430), M, [1, .7, .5, .4, .3, .2, .15, .1],
                                          [.07, .05, .04, .035, .03, .025, .02, .015], 0.2, r, drop=0.03, drop_t=0.01),
                                    burst(r, 0.02, 2000, 9000, 0.003) * 0.9), n=4)
        make("kkwaeng", lambda: gong(r.uniform(1050, 1200), [1, 1.53, 2.38, 3.4, 4.6], [1, .8, .6, .4, .25],
                                     [.45, .35, .25, .15, .1], 0.8, strike=0.6), n=3)
        make("kkwaeng_d", lambda: gong(r.uniform(1050, 1200), [1, 1.53, 2.38, 3.4], [1, .8, .6, .4],
                                       [.05, .04, .03, .02], 0.12, strike=0.7), n=3)
        make("jing", lambda: gong(r.uniform(110, 130), [1, 1.5, 2.1, 2.76, 3.7], [1, .5, .4, .25, .15],
                                  [5.0, 3.5, 2.5, 1.6, 1.0], 6.0, beat=0.004, strike=0.1), n=2)
        # China: bangu (dry high clapper drum), daluo (pitch falls), xiaoluo (pitch rises), bo (cymbals)
        make("bangu", lambda: mix_at(modes(r.uniform(700, 780), M[:4], [1, .6, .4, .3], [.025, .018, .012, .01],
                                           0.08, r), burst(r, 0.015, 2000, 9000, 0.002) * 0.9), n=4)
        make("daluo", lambda: gong(r.uniform(260, 300), [1, 1.9, 2.8, 3.9, 5.1], [1, .6, .45, .3, .2],
                                   [1.6, 1.1, .8, .5, .35], 2.5, bend=-0.13, bend_t=0.6, strike=0.25), n=2)
        make("xiaoluo", lambda: gong(r.uniform(620, 700), [1, 2.1, 3.3, 4.6], [1, .5, .35, .2], [.7, .45, .3, .2],
                                     1.2, bend=0.09, bend_t=0.15, strike=0.3), n=2)

        def bo():
            n = int(1.6 * SR)
            t = np.arange(n) / SR
            x = fft_filter(r.standard_normal(n), 1500, 12000)
            x /= np.abs(x).max()
            ring = sum(np.sin(TAU * f * t + r.uniform(0, TAU)) * r.uniform(0.2, 1)
                       for f in r.uniform(1800, 7000, 14)) / 6
            return (x * 0.8 + ring * 0.4) * np.exp(-t / 0.45)
        make("bo", bo, n=2)
        # India: the bayan (bass drum of the tabla): 'ge' with the wrist pressing the pitch up, 'ke' damped;
        # the dayan's damped 'te'. Its ringing 'na' and 'tin' are tuned to the track (see tuned()).
        make("ge", lambda: mix_at(modes(r.uniform(85, 100), [1, 2.0, 3.0], [1, .3, .1], [.5, .25, .15], 0.9, r,
                                        drop=-0.35, drop_t=0.18), burst(r, 0.02, 100, 1200, 0.006) * 0.3), n=3)
        make("ke", lambda: mix_at(modes(r.uniform(110, 130), [1, 1.6], [1, .4], [.04, .03], 0.1, r),
                                  burst(r, 0.03, 200, 3000, 0.008) * 0.6), n=3)
        make("te", lambda: mix_at(modes(r.uniform(500, 600), [1, 1.5], [1, .3], [.025, .015], 0.06, r),
                                  burst(r, 0.02, 1500, 7000, 0.003) * 0.7), n=3)
        self.tuned_cache = {}
        make("doum", lambda: mix_at(
            modes(r.uniform(105, 120), M, [1, .4, .25, .2, .1, .08, .05, .04], [.25, .15, .1, .08, .06, .05, .04, .03],
                  0.6, r, drop=0.05), burst(r, 0.03, 100, 1500, 0.006) * 0.4))
        make("tek", lambda: mix_at(modes(r.uniform(640, 700), [1, 1.63, 2.6, 3.4], [1, .6, .4, .2], [.09, .06, .04, .03],
                                         0.25, r), burst(r, 0.04, 2500, 9000, 0.006) * 0.9))

        def bell():
            f = r.uniform(560, 640)
            return mix_at(*(modes(ff, [1, 2.0, 2.76, 5.40, 8.93], [1, .4, .5, .3, .15], [5.0, 3.0, 2.5, 1.2, .7], 6.0, r)
                            for ff in (f, f * 1.003)))
        make("bell", bell, n=2)
        make("tamtam", self._tamtam, n=2)
        make("anvil", lambda: mix_at(modes(r.uniform(1800, 2000), [1, 2.32, 3.9, 5.6], [1, .6, .4, .25],
                                           [1.2, .8, .5, .3], 1.6, r), burst(r, 0.02, 2000, 10000, 0.003)), n=2)

        # ── war drums (2026-11-25). Their own generator, so adding them leaves every other sound's variants as
        # they were. ──
        w = np.random.default_rng(20261125)
        # Punch (v3). v1 were long soft booms (91–97% of the energy below 80 Hz); v2 added a pitch drop and a crack but
        # still left 60–80% below 80 Hz, and in the war mix removing every drum changed the loudness by 0.5 dB. A big
        # drum is heard by its body — the head's upper modes and the shell at 100–300 Hz — and the mallet's thwack
        # (150 Hz–1.2 kHz) and crack (1.5–6 kHz); the sub is felt. So: strong upper modes, a shell, a thwack, a crack.
        def big_drum(f, ring, shell, thwack, crack):
            head = modes(f, M, [1, .9, .8, .7, .6, .5, .42, .35],
                         [ring, ring * .6, ring * .5, ring * .4, ring * .32, ring * .25, ring * .2, ring * .16],
                         ring * 3 + 0.3, w, drop=1.0, drop_t=0.022)
            sh = modes(shell, [1, 1.5, 2.2, 3.1], [1.0, .7, .45, .3], [.1, .07, .05, .035], 0.4, w)
            return mix_at(head, sh, burst(w, 0.1, 150, 1200, 0.03) * thwack, burst(w, 0.04, 1500, 6000, 0.008) * crack)

        # beopgo: the great Korean temple drum, a cowhide barrel struck with two sticks
        make("beopgo", lambda: big_drum(w.uniform(50, 56), 0.5, w.uniform(115, 135), 3.0, 2.6), n=4)
        # odaiko: the biggest taiko, a heavy mallet
        make("odaiko", lambda: big_drum(w.uniform(44, 48), 0.7, w.uniform(95, 110), 3.4, 1.8), n=3)
        # davul: the war drum of the marching bands — a mallet on the bass head (dum), a thin rod on the other (tek)
        make("davul", lambda: mix_at(big_drum(w.uniform(66, 74), 0.3, w.uniform(150, 180), 2.6, 2.4),
                                     self._jingle(w, 0.15, 0.05)), n=4)

        # taiko for the battle: the same drum struck harder and closer — three players a few ms apart
        def wtaiko():
            out = np.zeros(int(1.6 * SR))
            for k in range(3):
                h = big_drum(w.uniform(54, 60), 0.42, w.uniform(130, 150), 3.0, 2.4)
                d = int(abs(w.normal(0, 0.005)) * SR) if k else 0
                out[d:d + len(h)] += h[: len(out) - d] * w.uniform(0.8, 1.0)
            return out
        make("wtaiko", wtaiko, n=3)
        make("davul_tek", lambda: mix_at(modes(w.uniform(380, 450), M[:5], [1, .6, .45, .3, .2],
                                               [.05, .04, .03, .025, .02], 0.15, w),
                                         burst(w, 0.02, 2000, 9000, 0.004) * 0.8), n=4)

    def _jingle(self, r, dur, level):
        n = int(dur * SR)
        out = np.zeros(n)
        for _ in range(int(r.integers(10, 22))):
            i = int(r.exponential(0.05) * SR)
            if i < n - 400:
                g = burst(r, 0.02, 3500, 11000, 0.004)
                out[i:i + len(g)] += g[: n - i] * r.uniform(0.2, 1.0)
        return out * level

    def _tamtam(self):
        """Tam-tam: dozens of inharmonic modes; the high ones bloom a moment after the strike."""
        r = self.rng
        t = np.arange(int(7 * SR)) / SR
        out = np.zeros_like(t)
        for _ in range(48):
            f = r.uniform(70, 3500) * (1 if r.random() < 0.7 else 0.5)
            bloom = 1 - np.exp(-t / (0.02 + 0.5 * (f / 3500)))
            out += r.uniform(0.2, 1.0) / (1 + f / 600) * np.sin(TAU * f * t + r.uniform(0, TAU)) * bloom * \
                np.exp(-t / r.uniform(2.0, 5.5))
        return mix_at(out, burst(r, 0.1, 50, 800, 0.03) * 0.2)

    def swell(self, dur, vel):
        """Suspended-cymbal / air swell rising into the next downbeat."""
        r = self.rng
        n = int(dur * SR)
        t = np.arange(n) / SR
        x = fft_filter(r.standard_normal(n), 3000, 12000)
        x /= x.std() + 1e-9
        shimmer = 1 + 0.3 * np.sin(TAU * 7 * t)
        return x * (t / dur) ** 2.5 * shimmer * 0.25 * vel

    def timp(self, m, vel, roll=0.0):
        r = self.rng
        f = float(mtof(m))
        hit = lambda: mix_at(modes(f, [1, 1.50, 1.98, 2.44, 2.94], [1, .6, .4, .25, .15], [2.2, 1.5, 1.1, .8, .6],
                                   2.6, r, drop=0.015), burst(r, 0.04, 80, 2000, 0.008) * 0.3)
        if not roll:
            return norm(hit()) * vel
        out = np.zeros(int((roll + 2.6) * SR))
        t = 0.0
        while t < roll:
            h = hit()
            s = int(t * SR)
            out[s:s + len(h)] += h[: len(out) - s] * (0.2 + 0.8 * (t / roll) ** 1.5) * r.uniform(0.8, 1.0)
            t += r.uniform(0.055, 0.075)
        return norm(out) * vel

    TUNED = ("na", "tin", "block", "bowl")

    def tuned(self, sound, m):
        """Pitched percussion, tuned to the track (MIDI m), rendered once per pitch and kept (round robin of 2).
          na / tin  the tabla's dayan: near-harmonic modes from its black syahi patch; 'na' rings, 'tin' less
          block     a temple block (wooden fish): a hollow wooden knock
          bowl      a Tibetan singing bowl: slow-beating mode pairs that ring for many seconds"""
        key = (sound, round(float(m) * 4))
        v = self.tuned_cache.get(key)
        if v is None or len(v) < 2:
            r, f = self.rng, float(mtof(m))
            if sound in ("na", "tin"):
                dec = (.45, .3, .22, .16, .12) if sound == "na" else (.16, .1, .08, .06, .05)
                x = mix_at(modes(f, [1, 2.0, 3.0, 4.0, 5.02], [1, .45, .35, .2, .1], dec, 1.0, r, drop=0.01),
                           burst(r, 0.015, 1500, 8000, 0.003) * 0.4)
            elif sound == "block":
                x = mix_at(modes(f, [1, 2.68, 4.1], [1, .3, .12], [.07, .03, .015], 0.2, r),
                           burst(r, 0.01, f * 2, f * 8, 0.002) * 0.5)
            else:
                t = np.arange(int(9 * SR)) / SR
                x = np.zeros_like(t)
                for rt, a, d in ((1, 1, 7.0), (2.71, .5, 4.5), (5.12, .25, 2.8), (8.2, .1, 1.6)):
                    for det in (1.0, 1.0 + r.uniform(0.002, 0.005)):           # the bowl's slow wah-wah
                        x += a * np.sin(TAU * f * rt * det * t + r.uniform(0, TAU)) * np.exp(-t / d)
                x = mix_at(x * (1 - np.exp(-t / 0.004)), burst(r, 0.02, 800, 6000, 0.005) * 0.15)
            v = self.tuned_cache.setdefault(key, [])
            v.append(norm(x))
            if len(self.tuned_cache) > 200:
                self.tuned_cache.clear()
        return v[int(self.rng.integers(len(v)))]

    def render(self, note):
        if note.inst == "timpani":
            return self.timp(note.m, note.vel, note.art.get("roll", 0.0))
        s = note.art["sound"]
        if s == "swell":
            return self.swell(note.dur, note.vel)
        if s in self.TUNED:
            return self.tuned(s, note.m) * note.vel
        v = self.kit[s]
        return v[int(self.rng.integers(len(v)))] * note.vel


ORCHESTRA = {
    "violins": Violins, "violas": Violas, "cellos": Cellos, "basses": Basses, "octobass": Octobass,
    "khuur": MorinKhuur, "tagelharpa": Tagelharpa, "hurdy": HurdyGurdy, "buzz": HurdyBuzz,
    "flute": Flute, "willow": WillowFlute, "ocarina": Ocarina, "ney": Ney,
    "cbcl": ContrabassClarinet, "serpent": Serpent, "horns": Horns, "trombones": Trombones, "tuba": Tuba,
    "organ": Organ, "harp": Harp, "lyre": Lyre, "yatga": Yatga, "dombra": Dombra, "saz": Saz,
    "choir_b": ChoirBass, "choir_t": ChoirTenor, "choir_a": ChoirAlto, "choir_s": ChoirSoprano,
    "voice": ThroatSinger, "jaw": JawHarp,
}
