"""The orchestra on a stage, the rooms, the master bus, and the bar-by-bar renderer the audio engine pulls."""

from __future__ import annotations

import math

import numpy as np

from .compose import HIDDEN, STYLE_NAMES, STYLES, write_track
from .core import F32, SR, TAU, Bus, band_noise, Carry, Compressor, fft_conv, fft_filter, pan_gains, pname, tone_fir
from .instruments import ORCHESTRA, Drums

STAGE = {  # pan (−1 … 1), gain, reverb send — roughly an orchestra's seating, folk players up front
    "violins": (-0.45, 0.55, 0.45), "violas": (0.15, 0.6, 0.45), "cellos": (0.35, 1.0, 0.4),
    "basses": (0.5, 0.45, 0.25), "octobass": (0.1, 1.3, 0.12),
    "horns": (-0.3, 0.7, 0.55), "trombones": (0.3, 0.3, 0.45), "tuba": (0.4, 0.5, 0.3),
    "choir_s": (-0.2, 0.42, 0.6), "choir_a": (0.2, 0.42, 0.6), "choir_t": (-0.15, 0.42, 0.55),
    "choir_b": (0.15, 0.4, 0.5), "organ": (0.0, 0.4, 0.6),
    "harp": (-0.55, 1.1, 0.45), "lyre": (-0.25, 1.2, 0.3), "yatga": (-0.4, 0.55, 0.35),
    "dombra": (-0.3, 0.5, 0.25), "saz": (-0.25, 0.6, 0.3),
    "khuur": (-0.1, 1.2, 0.4), "tagelharpa": (-0.1, 1.2, 0.35), "hurdy": (0.15, 0.55, 0.3),
    "buzz": (0.15, 2.5, 0.25), "flute": (0.2, 1.05, 0.45), "willow": (0.25, 1.05, 0.45),
    "ocarina": (0.25, 0.55, 0.5), "ney": (0.05, 0.6, 0.5), "cbcl": (0.2, 0.5, 0.25),
    "serpent": (-0.2, 0.5, 0.25), "voice": (0.0, 0.55, 0.4), "jaw": (0.1, 0.5, 0.2),
    "drum": (0.0, 1.4, 0.3), "timpani": (0.0, 1.1, 0.45),
    "bigdrum": (0.0, 1.4, 0.3),                                  # war: the big drums on their own bus (the duck key)
}
LOW_HITS = {"wtaiko", "beopgo", "odaiko", "davul", "taiko", "taiko_mid", "shaman", "frame", "doum", "tamtam", "kung", "jing", "daluo", "ge"}
HIGH_HITS = {"davul_tek", "taiko_rim", "frame_rim", "tek", "hoof", "anvil", "stick", "shime", "kane", "hyoshigi", "deok",
             "kkwaeng", "bangu", "xiaoluo", "na", "tin", "te", "block"}
CACHED = {"spic", "pizz"}
BIG_DRUMS = {"wtaiko", "beopgo", "odaiko", "davul"}
VOICES = {"choir_b", "choir_t", "choir_a", "choir_s", "voice"}


def stage_of(style, inst):
    """(pan, gain, reverb send) of an instrument: STAGE, unless the style moves it (STYLES[style]['stage'])."""
    return STYLES[style].get("stage", {}).get(inst, STAGE[inst])


def presence_fir(db, fc, octaves, taps=511):
    """Linear-phase bell boost of `db` at fc, `octaves` wide (a voice's presence region), unity elsewhere."""
    f = np.fft.rfftfreq(4096, 1 / SR)
    lf = np.log2(np.maximum(f, 1.0) / fc)
    g = 1 + (10 ** (db / 20) - 1) * np.exp(-0.5 * (lf / (octaves / 2.355)) ** 2)
    h = np.fft.irfft(g, 4096)
    return np.roll(h, taps // 2)[:taps] * np.blackman(taps)
SHORT_MODE = {"minor pentatonic": "minor pent.", "suspended pentatonic": "sus pent.", "harmonic minor": "harm. minor",
              "phrygian dominant": "phryg. dom."}


def make_ir(rng, seconds, t60s, predelay=0.02, er=12):
    """Stereo reverb impulse response: early reflections, then decorrelated noise per channel whose decay is
    faster in high bands; nothing below ~200 Hz (the low end stays dry and focused). Unit energy."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = np.zeros((n, 2))
    for c in range(2):
        for (lo, hi), t60 in zip(((200, 700), (700, 2200), (2200, 5000), (5000, 12000)), t60s):
            ir[:, c] += fft_filter(rng.standard_normal(n), lo, hi) * np.exp(-6.9 * t / t60)
        for _ in range(er):
            ir[int(rng.uniform(0.008, 0.07) * SR), c] += rng.uniform(-1, 1) * 2.0
    ir *= 1 - np.exp(-t / 0.008)[:, None]
    ir /= np.sqrt((ir ** 2).sum(0))
    return np.concatenate([np.zeros((int(predelay * SR), 2)), ir])


def master_eq(lp, taps=1023, air=1.0, fc=5000.0, low=1.0, fl=90.0):
    """Linear-phase master EQ: an optional 'air' shelf from ~5 kHz, an optional low shelf below `fl` (depth),
    and a gentle 12 dB/oct roll-off at `lp` (automated for intro/outro sweeps)."""
    f = np.fft.rfftfreq(4096, 1 / SR)
    shelf = 1 + (air - 1) / (1 + (fc / np.maximum(f, 1.0)) ** 2)
    shelf *= 1 + (low - 1) / (1 + (f / fl) ** 2)
    h = np.fft.irfft(shelf / np.sqrt(1 + (f / lp) ** 4), 4096)
    h = np.roll(h, taps // 2)[:taps] * np.blackman(taps)
    return h / h.sum()


BODY_OF = {  # instrument → body family (voices and drums carry their own resonances)
    **{k: "strings" for k in ("violins", "violas", "cellos", "basses", "octobass", "tagelharpa", "khuur", "hurdy")},
    **{k: "flute" for k in ("flute", "willow", "ocarina", "ney")},
    **{k: "bore" for k in ("cbcl", "serpent", "horns", "trombones", "tuba")},
    **{k: "box" for k in ("harp", "lyre", "yatga", "dombra", "saz")},
}
BODIES = {  # (lowest, highest mode Hz, modes, Q range, length s, direct share)
    "strings": (70, 6000, 90, (12, 45), 0.25, 0.5),
    "flute": (300, 7000, 40, (20, 60), 0.12, 0.75),
    "bore": (60, 3000, 50, (15, 50), 0.2, 0.65),
    "box": (90, 5000, 70, (10, 35), 0.25, 0.5),
}


def mountain_ir(rng):
    """Night air over snow: a dark, open reverb (highs die fast; snow swallows them) with faint, low-passed
    echoes coming back from the valley walls."""
    ir = make_ir(rng, 4.5, (3.6, 2.6, 1.2, 0.45), 0.045, 6)
    n = len(ir)
    for delay, g in ((0.41, 0.35), (0.93, 0.2), (1.62, 0.1)):
        i = int(delay * SR)
        L = int(0.25 * SR)
        echo = fft_filter(rng.standard_normal((L, 2)), 150, 1200) * np.exp(-np.arange(L) / (0.05 * SR))[:, None]
        echo *= g / (np.sqrt((echo ** 2).sum(0)) + 1e-9)
        ir[i:i + L] += echo[: n - i]
    return ir / np.sqrt((ir ** 2).sum(0))


def make_body(rng, lo, hi, n, qr, length, direct):
    """A dense modal body: many narrow, irregular resonances (what gives wood its grain), plus the direct
    sound. Unit energy, so it colours without changing level."""
    t = np.arange(int(length * SR)) / SR
    f = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
    tau = rng.uniform(*qr, n) / (np.pi * f)
    # low modes ring longer (tau ∝ Q/f); weight by 1/√tau so every mode carries similar energy — otherwise the
    # "wood" acts as a heavy low-pass and turns everything to mud
    # and modes are spread evenly in log-frequency, so weight by √f as well for a flat average response
    amp = rng.standard_normal(n) / np.sqrt(tau) * (f / 500) ** 0.4
    h = (amp[:, None] * np.exp(-t[None, :] / tau[:, None]) * np.sin(TAU * f[:, None] * t[None, :])).sum(0)
    h *= math.sqrt(1 - direct ** 2) / (np.sqrt((h ** 2).sum()) + 1e-12)
    h[0] += direct
    return h


WEATHER = {  # wind body, howling, blizzard hiss, chance per bar of a distant wolf
    "clear": dict(wind=0.45, howl=0.0, hiss=0.0, wolf=0.012),
    "snowfall": dict(wind=0.8, howl=0.25, hiss=0.15, wolf=0.006),
    "storm": dict(wind=1.5, howl=1.0, hiss=0.8, wolf=0.0),
}
LOW_LAYERS = ("octobass", "basses", "cbcl", "serpent", "tuba")


def block_rms(x, n):
    """RMS per 1024-sample block (mono), the resolution the visuals read everything at."""
    m = n - n % 1024
    if x.ndim == 2:
        x = x.mean(1)
    return np.sqrt((x[:m].reshape(-1, 1024) ** 2).mean(1)) if m else np.zeros(0)


class Orchestra:
    def __init__(self, rng):
        self.rng = rng
        mk = lambda cls: cls(np.random.default_rng(int(rng.integers(1 << 62))))
        self.inst = {k: mk(c) for k, c in ORCHESTRA.items()}
        self.drums = mk(Drums)
        self.irs = {"mountain": mountain_ir(rng),
                    "cathedral": make_ir(rng, 6.0, (5.2, 4.4, 3.2, 1.8), 0.035, 16),
                    "hall": make_ir(rng, 3.6, (2.8, 2.3, 1.7, 0.9)),
                    "room": make_ir(rng, 2.0, (1.5, 1.2, 0.85, 0.5), 0.012)}
        self.cache = {}
        self.bodies = {k: make_body(rng, *v) for k, v in BODIES.items()}

    def render(self, note):
        if note.art.get("rr"):                # war: short notes repeated hundreds of times; two variants each
            key = (note.inst, round(note.m * 20), round(note.vel * 8), round(note.dur * 20),
                   tuple(sorted((k, str(v)) for k, v in note.art.items() if k not in ("rr", "pan"))))
            v = self.cache.setdefault(key, [])
            if len(v) < 2:
                y = self._render(note).astype(F32)
                self.rr_bytes = getattr(self, "rr_bytes", 0) + y.nbytes
                if self.rr_bytes > 400e6:     # bounded memory: start over (the cache is per track anyway)
                    self.cache.clear()
                    self.rr_bytes = 0
                self.cache.setdefault(key, []).append(y)
                return y
            return v[int(self.rng.integers(len(v)))]
        return self._render(note)

    def _render(self, note):
        if note.inst in ("drum", "timpani"):
            x = self.drums.render(note)
            return np.stack([x, x], 1) * 0.7071
        art = note.art.get("art")
        if art in CACHED:                     # repeated short notes: a few round-robin variants each
            key = (note.inst, round(note.m * 20), art, round(note.vel * 8))
            v = self.cache.setdefault(key, [])
            if len(v) < 3:
                v.append(self.inst[note.inst].render(note))
                return v[-1]
            return v[int(self.rng.integers(len(v)))]
        return self.inst[note.inst].render(note)


class Mixer:
    """Buses → stage → room (cathedral / hall / room per style, tails carried across bars and tracks)
    → fire ambience → low end kept mono → glue compressor → gentle tone → soft saturation."""
    VERB = 0.55
    MASTER = 0.9

    def __init__(self, orch):
        self.orch, self.r = orch, np.random.default_rng(int(orch.rng.integers(1 << 62)))
        self.verb = {k: Carry() for k in orch.irs}
        self.verb_H = {k: {} for k in orch.irs}
        self.H = {}                                          # cached spectra of fixed filters, per nfft
        self.tone = Carry()
        self.body = {}
        self.lowx = Carry()
        self.duck_env = Carry()
        self.xover = tone_fir(120, 511, 4)
        self.D = 511 // 2
        self.hist = np.zeros((self.D, 2))
        self.comp = Compressor(thresh_db=-22, ratio=2.2, attack=0.03, release=0.35, knee=8, makeup_db=3)
        self.fire_rumble = 0.0
        self.gust_ph = self.r.uniform(0, TAU, 6)
        self.howl_ph = 0.0
        self.t = 0
        self.gust_blocks, self.pops = np.zeros(0), []

    def wind(self, n, amount, howl=0.0, hiss=0.0):
        """Mountain wind: a low rumble and a hollow whistle band swelling in slow gusts (continuous across bars,
        slightly different in each ear). In a storm the gusts howl — narrowband noise (slow noise ring-modulated
        onto a carrier) gliding up and down with the gust — and a blizzard hiss rides on top.
        The gust curve is kept per 1024-sample block for the visuals (snow, flowers, storm haze)."""
        r = self.r
        t = (self.t + np.arange(n)) / SR
        ph = self.gust_ph
        gust = lambda k: (0.55 + 0.25 * np.sin(TAU * 0.071 * t + ph[k]) + 0.15 * np.sin(TAU * 0.17 * t + ph[k + 1])
                          + 0.05 * np.sin(TAU * 0.43 * t + ph[k + 2])) ** 2
        out = np.zeros((n, 2))
        gm = np.zeros(n)
        for c in range(2):
            rumble = band_noise(r, n, 50, 400, 2)
            whistle = band_noise(r, n, 450, 1400, 6)
            g = gust(3 * c % 4)
            gm += g / 2
            out[:, c] = (0.03 * rumble / (rumble.std() + 1e-9) + 0.012 * whistle / (whistle.std() + 1e-9) * g) * g
        if howl:
            f = 330 + 520 * np.clip(gm, 0, 1.2)                      # the howl rises with each gust
            phase = self.howl_ph + TAU * np.cumsum(f) / SR
            self.howl_ph = float(phase[-1] % TAU)
            for c in range(2):
                nb = band_noise(r, n, None, 70, 2)
                nb2 = band_noise(r, n, None, 50, 2)
                x = nb / (nb.std() + 1e-9) * np.sin(phase * (1 + 0.004 * c)) + \
                    0.5 * nb2 / (nb2.std() + 1e-9) * np.sin(phase * 1.49 + 1.3)
                out[:, c] += 0.009 * howl * x * gm ** 1.5
        if hiss:
            for c in range(2):
                h = band_noise(r, n, 2500, 9000)
                out[:, c] += 0.006 * hiss * h / (h.std() + 1e-9) * gm ** 1.5
        self.gust_blocks = np.clip(gm[: n - n % 1024].reshape(-1, 1024).mean(1) / 0.9, 0, 1.3)
        return out * amount

    def wolf(self, n):
        """A wolf far up the valley: one long howl gliding up, holding with a slow waver, falling away."""
        r = self.r
        L = int(r.uniform(3.0, 4.2) * SR)
        t = np.arange(L) / SR
        T = L / SR
        f0 = r.uniform(360, 420)
        f = np.interp(t, [0, 0.7, T * 0.6, T], [f0, f0 * 1.45, f0 * 1.4, f0 * 1.08])
        f *= 1 + 0.012 * np.sin(TAU * 5.2 * t) * np.clip(t - 0.8, 0, 1)
        ph = TAU * np.cumsum(f) / SR
        x = np.sin(ph) + 0.3 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)
        x *= np.clip(t / 0.35, 0, 1) * np.clip((T - t) / 1.2, 0, 1) ** 1.5
        x = fft_filter(x, 200, 1800) * 0.02                          # far away: thin and dark
        out = np.zeros((n, 2))
        i = int(r.integers(0, max(1, n - 1)))
        gl, gr = pan_gains(r.uniform(-0.8, 0.8))
        e = min(n, i + L)
        out[i:e, 0], out[i:e, 1] = x[: e - i] * gl, x[: e - i] * gr
        if e - i < L:
            self.wolf_tail = np.stack([x[e - i:] * gl, x[e - i:] * gr], 1)
        return out

    def fire(self, n, amount):
        """A campfire: a low breathing roar, a soft hiss, and pops and cracks of every size."""
        r = self.r
        roar = band_noise(r, n, 40, 350, 2) * (1 + 0.5 * np.sin(TAU * 0.13 * np.arange(n) / SR
                                                                                    + self.fire_rumble))
        self.fire_rumble += TAU * 0.13 * n / SR
        hiss = band_noise(r, n, 1500, 7000)
        out = np.zeros((n, 2))
        out += (0.012 * roar / (roar.std() + 1e-9))[:, None] + (0.004 * hiss / (hiss.std() + 1e-9))[:, None] * \
            np.array([0.8, 1.0])
        self.pops = []
        for _ in range(r.poisson(9 * n / SR)):
            i = int(r.integers(0, n))
            size = r.exponential(1.0)
            self.pops.append((i, float(min(size, 4))))
            L = int(SR * (0.002 + 0.01 * min(size, 3)))
            pop = fft_filter(r.standard_normal(L), 600 + 2000 / (1 + size), 9000) * np.exp(-np.arange(L) / (L / 4))
            pop *= 0.1 * min(size, 4) / (np.abs(pop).max() + 1e-9)
            gl, gr = pan_gains(r.uniform(-0.6, 0.6))
            e = min(n, i + L)
            out[i:e, 0] += pop[: e - i] * gl
            out[i:e, 1] += pop[: e - i] * gr
        return out * amount

    def duck_under_drums(self, bus, n, depth_db, lo, hi, release=0.06, skip=()):
        """Sidechain ducking (war): each big-drum hit pulls the rest of the orchestra down by up to depth_db for a
        moment, so the hit lands in the hole it makes. The key is the big drums' level (rectified, smoothed over
        `release` seconds, carried across bars): no cut below `lo`, full depth at `hi`, so the cut follows the hits
        instead of sitting still (the drums play on nearly every beat)."""
        keys = [bus[k] for k in ("bigdrum", "timpani") if k in bus]
        if not keys:
            return bus
        e = np.abs(sum(keys)).max(1)
        L = int(6 * release * SR)
        kern = np.exp(-np.arange(L) / (release * SR)) / (release * SR)
        env = self.duck_env.add(fft_conv(e, kern, self.H.setdefault(("duck", L), {})), n)
        red = depth_db * np.clip((env - lo) / (hi - lo), 0, 1)
        g = (10 ** (-red / 20))[:, None]
        self.duck_stats = f"key p10 {np.percentile(env, 10):.2f} p50 {np.median(env):.2f} p90 {np.percentile(env, 90):.2f}; "                           f"cut mean {red.mean():.1f} dB, p10 {np.percentile(red, 10):.1f}, p90 {np.percentile(red, 90):.1f}"
        keep = {"drum", "bigdrum", "timpani", *skip}
        return {k: (x if k in keep or k.split("|")[0] in keep else x * g) for k, x in bus.items()}

    def process(self, bus, n, tr, lp):
        S = STYLES[tr.style]
        zero = np.zeros((n, 2))
        bus = dict(bus)
        duck = S.get("duck")
        if duck:
            bus = self.duck_under_drums(bus, n, *duck, skip=S.get("duck_skip", ()))
        pres = S.get("presence")
        # each instrument through its family's body: buses sharing a body are summed first (dry and reverb send
        # side by side, 4 columns) and convolved once — identical to one convolution per bus, as it is linear
        dry, send, fams = zero.copy(), zero.copy(), {}
        for b, x in bus.items():
            base = b.split("|")[0]                                   # 'violins|lead': a tagged bus of violins
            fam = "presence" if pres and base in VOICES else BODY_OF.get(base)
            sd = stage_of(tr.style, base)[2]
            if fam:
                acc = fams.setdefault(fam, np.zeros((n, 4)))
                acc[:, :2] += x
                acc[:, 2:] += sd * x
            else:
                dry += x
                send += sd * x
        for fam, acc in fams.items():
            if fam == "presence":                                    # the voices, brought forward (war)
                h = self.H.setdefault(("presence_fir", tuple(pres)), presence_fir(*pres))
            else:
                h = self.orch.bodies[fam]
            y = self.body.setdefault(fam, Carry()).add(fft_conv(acc, h, self.H.setdefault(("body", fam), {})), n)
            dry += y[:, :2]
            send += y[:, 2:]
        w = WEATHER.get(getattr(tr, "weather", "snowfall"), WEATHER["snowfall"])
        howl = zero.copy()                                           # a distant wolf: mostly its valley echo
        tail = getattr(self, "wolf_tail", None)
        if tail is not None:
            k = min(n, len(tail))
            howl[:k] += tail[:k]
            self.wolf_tail = tail[k:] if len(tail) > k else None
        if S.get("wind") and w["wolf"] and self.r.random() < w["wolf"]:
            howl += self.wolf(n)
        dry += howl * 0.3
        send += howl * 2.5
        wet = np.zeros((n, 2))
        for k, ir in self.orch.irs.items():
            if k == S["reverb"]:
                y = fft_conv(send[:, 0], ir[:, 0], self.verb_H[k].setdefault("L", {}))
                y = np.stack([y, fft_conv(send[:, 1], ir[:, 1], self.verb_H[k].setdefault("R", {}))], 1)
            else:
                y = np.zeros((n, 2))
            wet += self.verb[k].add(y, n)
        mix = dry + self.VERB * S.get("verb", 1.0) * wet
        if S.get("fire"):
            mix += self.fire(n, S["fire"])
        if S.get("wind"):
            e = getattr(tr, "energy_now", 0.5)
            mix += self.wind(n, S["wind"] * w["wind"] / 0.8, w["howl"] * (0.6 + 0.6 * e), w["hiss"] * (0.6 + 0.6 * e))
        else:
            self.gust_blocks = np.zeros(n // 1024)
        # the low end in mono (below ~120 Hz): remove the low part of the side signal. The linear-phase
        # low-pass delays by half its length, so the dry mid and side are delayed by the same amount.
        mid, side = (mix[:, 0] + mix[:, 1]) / 2, (mix[:, 0] - mix[:, 1]) / 2
        side_lo = self.lowx.add(fft_conv(side, self.xover, self.H.setdefault("xover", {})), n)
        hist = np.concatenate([self.hist, np.stack([mid, side], 1)])
        self.hist = hist[-self.D:]
        mid_d, side_d = hist[:n, 0], hist[:n, 1] - side_lo
        mix = np.stack([mid_d + side_d, mid_d - side_d], 1)
        mix = self.comp(mix)
        warm = S.get("reverb") == "mountain"
        ek = ("eq", round(lp), warm)
        if ek not in self.H:                                         # lp only moves in intro/outro sweeps
            if len(self.H) > 64:
                self.H = {k: v for k, v in self.H.items() if k[0] != "eq"}
            self.H[ek] = (master_eq(lp, air=1.0 if warm else 2.0, low=1.5 if warm else 1.0, fl=80.0), {})
        eq, eqH = self.H[ek]
        y = self.tone.add(fft_conv(mix, eq, eqH), n) * self.MASTER * S["trim"]
        self.t += n
        return np.tanh(y + 0.02) - math.tanh(0.02)


class Composer:
    """Writes one whole track at a time, then renders it bar by bar (next_bar), forever."""

    def __init__(self, rng, style=None):
        self.rng = rng
        self.orch = Orchestra(rng.spawn(1)[0])       # sound design never shifts the notes a seed writes
        self.mix_rng = np.random.default_rng(int(self.orch.rng.integers(1 << 62)))
        self.style = style
        self.force = None                             # a style the listener asked for (^w → 'war'), until undone
        self.track_no = int(rng.integers(1, 40))
        self.tr = None
        self.restart_at(0)

    def restart_at(self, pos):
        self.pos = pos
        self.buses = {}
        self._ready = []
        self.mixer = Mixer(self.orch)
        self.new_track()

    def new_track(self):
        self.track_no += 1
        style = self.force or self.style
        if style is None:                             # a radio: never the same style twice in a row
            options = [s for s in STYLES if s not in HIDDEN and (self.tr is None or s != self.tr.style)]
            style = options[int(self.rng.integers(len(options)))]
        self.tr = write_track(self.rng, style)
        self.orch.cache.clear()
        self.orch.rr_bytes = 0
        self.bar, self.ev = 0, 0

    def toggle_war(self):
        """^w: war until pressed again. Takes effect at the next restart (the caller sets engine.skip)."""
        self.force = None if self.force == "war" else "war"
        return self.force

    SHORT_BAR = 1.6          # seconds: bars shorter than this are mixed in pairs (the mixer's cost is mostly per call)

    def next_bar(self):
        """(audio, info) for the next bar. Short bars (war at 200 bpm: ~1.2 s) are rendered and mixed two at a
        time — the reverb, compressor and body convolutions cost about the same per call whatever its length —
        and handed out one by one."""
        if getattr(self, "_ready", None):
            return self._ready.pop(0)
        if self.bar >= self.tr.nbars:
            self.new_track()
        tr, b = self.tr, self.bar
        bars = [b]
        if tr.bar_t(b + 1) - tr.bar_t(b) < self.SHORT_BAR and b + 1 < tr.nbars:
            bars.append(b + 1)
        T0, T1 = tr.bar_t(b), tr.bar_t(bars[-1] + 1)
        S0 = int(round(T0 * SR))
        edges = [int(round(tr.bar_t(k) * SR)) - S0 for k in bars] + [int(round(T1 * SR)) - S0]
        N = edges[-1]
        kicks, snares = [], []
        ev0 = self.ev
        while self.ev < len(tr.events) and tr.events[self.ev].t < T1:
            note = tr.events[self.ev]
            self.ev += 1
            mono = note.inst == "drum" and not note.art.get("rr")     # drums are mono: no stereo copy per hit
            x = self.orch.drums.render(note) if mono else self.orch.render(note)
            off = max(0, int(round(note.t * SR)) - S0)
            pan, gain, _ = stage_of(tr.style, note.inst)
            if note.inst in ("drum", "timpani"):
                gain *= STYLES[tr.style].get("drum_gain", 1.0)
            pan = float(np.clip(note.art.get("pan", pan) + self.mix_rng.normal(0, 0.03), -1, 1))
            gl, gr = pan_gains(pan)
            if mono:
                k = 0.7071 * math.sqrt(2) * gain
                name = "bigdrum" if note.art.get("sound") in BIG_DRUMS else "drum"
                if name == "bigdrum":
                    k *= STYLES[tr.style].get("big_gain", 1.0)
                self.buses.setdefault(name, Bus()).add_mono(off, x, gl * k, gr * k)
            else:
                name = note.inst + "|" + note.art["bus"] if "bus" in note.art else note.inst   # optional tag
                self.buses.setdefault(name, Bus()).add(off, x * (np.array([gl, gr]) * math.sqrt(2) * gain))
            snd = note.art.get("sound", "")
            if note.inst == "timpani" or snd in LOW_HITS:
                kicks.append(off)
            elif snd in HIGH_HITS:
                snares.append(off)
        audio = {k: bus.take(N) for k, bus in self.buses.items()}
        sec = tr.section_at(b)
        energy = tr.bar_energy[b] if getattr(tr, "bar_energy", None) else sec.energy
        tr.energy_now = energy
        lp = STYLES[tr.style].get("lp") or (10000.0 if STYLES[tr.style].get("reverb") == "mountain" else 16000.0)
        if sec.label in ("intro", "dusk"):
            lp *= 0.3 + 0.7 * (b - sec.start + 1) / sec.bars
        elif sec.label in ("outro", "ash"):
            lp *= 1 - 0.6 * (b - sec.start + 1) / sec.bars
        y = self.mixer.process(audio, N, tr, max(800.0, lp))
        gust, pops = self.mixer.gust_blocks, self.mixer.pops
        out = []
        for j, bb in enumerate(bars):
            a, z = edges[j], edges[j + 1]
            n = z - a
            sl = {k: v[a:z] for k, v in audio.items()}
            sec = tr.section_at(bb)
            energy = tr.bar_energy[bb] if getattr(tr, "bar_energy", None) else sec.energy
            # what the visuals follow: the lead's phrases, the low layers, plucked embers, chord changes
            lead_env = block_rms(sl[tr.lead], n) if tr.lead in sl else np.zeros(n // 1024)
            lows = [sl[k] for k in LOW_LAYERS if k in sl]
            bass_env = block_rms(sum(lows), n) if lows else np.zeros(n // 1024)
            t_a, t_z = tr.bar_t(bb), tr.bar_t(bb + 1)
            leads, plucks = [], []
            for e in tr.events[ev0:self.ev]:
                if not (t_a <= e.t < t_z or (j == 0 and e.t < t_a)):
                    continue
                off = self.pos + max(0, int(round(e.t * SR)) - S0 - a)
                if e.inst == tr.lead:
                    leads.append((off, float(e.vel), float(e.m)))
                elif e.inst == getattr(tr, "ember", None):
                    plucks.append(off)
            chords = [self.pos] if bb > 0 and tr.chords[bb] != tr.chords[bb - 1] else []
            names = getattr(tr, "chord_names", None)
            if names:
                chord = names[bb]
            else:
                d = tr.chords[bb]
                ch = tr.scale.chord(d)
                root = tr.scale.pitch(d)
                third = [(tr.scale.pitch(c) - root) % 12 for c in ch[1:]]
                third = [x for x in third if 2.5 < x < 4.5]
                chord = pname(root) + (("m" if third[0] < 3.5 else "") if third else "5")
            groups = tr.groups_of(bb)
            yb = y[a:z]
            blocks = yb[: n - n % 1024].reshape(-1, 1024, 2)
            last = j == len(bars) - 1
            info = {
                "start": self.pos, "length": n, "beat_len": (t_z - t_a) / len(groups) * SR, "beats": len(groups),
                "beat0": tr.beat0(bb), "bar": bb, "bpm": int(round(tr.bpm(bb))), "section": sec.label,
                "track_no": self.track_no, "track": f"{tr.name} · {STYLE_NAMES[tr.style]}",
                "key": f"{pname(tr.scale.tonic)} {SHORT_MODE.get(tr.mode, tr.mode)} · {tr.meter_of(bb)}",
                "chord": chord, "style": STYLE_NAMES[tr.style],
                "env": np.sqrt((blocks ** 2).mean(axis=(1, 2))),
                "kicks": [self.pos + k - a for k in kicks if a <= k < z or (last and k >= z)],
                "snares": [self.pos + s - a for s in snares if a <= s < z or (last and s >= z)],
                "lead_env": lead_env, "bass_env": bass_env,
                "gust": gust[a // 1024: a // 1024 + n // 1024],
                "leads": leads, "plucks": plucks, "chords": chords,
                "pops": [(self.pos + i - a, sz) for i, sz in pops if a <= i < z],
                "energy": energy, "weather": getattr(tr, "weather", "snowfall"),
                "war": tr.style == "war", "x": tr.bar_x[bb] if getattr(tr, "bar_x", None) else 0.0,
            }
            self.pos += n
            out.append((yb.astype(F32), info))
        self.bar = bars[-1] + 1
        self._ready = out[1:]
        return out[0]
