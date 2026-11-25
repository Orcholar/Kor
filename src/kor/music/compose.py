"""Composition: one mood. Alone at a fire on a snowy mountain at night: slow, sparse, warm, deep.

Three variants keep the radio from repeating itself (never the same twice in a row):
  hearth    by the fire: tagelharpa or hurdy-gurdy, lyre embers, a willow flute answering
  snowfall  a solo cello bowed over the fingerboard, a low flute, contrabass clarinet under the octobass
  soul      alone: morin khuur, khöömei breath, serpent under the octobass

Every track: a deep drone that never leaves (octobass + a low reed), chords that change every 6–12 s,
mostly over a tonic pedal, one lonely melody with long notes and long silences, embers (sparse plucked
notes), hummed low voices, and in the middle a faint heartbeat. Wind and fire throughout (mix.py).
The older writing tools (ostinati, grooves) remain in Writer but this mood barely uses them.
"""

from __future__ import annotations

import itertools

import numpy as np

from .core import Note, pname
from .instruments import ORCHESTRA

MODES = {  # cents above the tonic
    "aeolian": [0, 200, 300, 500, 700, 800, 1000],
    "dorian": [0, 200, 300, 500, 700, 900, 1000],
    "phrygian": [0, 100, 300, 500, 700, 800, 1000],
    "harmonic minor": [0, 200, 300, 500, 700, 800, 1100],
    "phrygian dominant": [0, 113, 384, 498, 702, 792, 996],     # makam hicaz, Turkish intervals
    "minor pentatonic": [0, 300, 500, 700, 1000],
    "suspended pentatonic": [0, 200, 500, 700, 1000],
}

PROGS7 = {  # degrees, one chord per bar (or per two bars when bars are short)
    "aeolian": [[0, 5, 2, 6], [0, 3, 5, 4], [0, 6, 5, 4], [0, 5, 3, 4], [5, 6, 0, 0], [0, 3, 6, 2]],
    "dorian": [[0, 3, 0, 6], [0, 6, 3, 0], [0, 2, 3, 6], [0, 3, 5, 6]],
    "phrygian": [[0, 1, 0, 6], [0, 1, 5, 6], [0, 6, 5, 1], [0, 3, 1, 0]],
    "harmonic minor": [[0, 5, 3, 4], [0, 3, 4, 0], [0, 5, 1, 4], [0, 6, 5, 4]],
    "phrygian dominant": [[0, 1, 0, 6], [0, 6, 1, 0], [0, 3, 1, 0]],
}
PROGS5 = [[0, 0, 3, 4], [0, 4, 3, 0], [0, 3, 0, 4], [3, 4, 0, 0]]

METERS = {"4/4": [2, 2, 2, 2], "3/4": [2, 2, 2], "6/8": [3, 3], "12/8": [3, 3, 3, 3]}

# melodic rhythm motifs per meter: (pulse, length in pulses); the pulse is an eighth note
MOTIFS = {
    "4/4": [[(0, 3), (3, 1), (4, 4)], [(0, 2), (2, 2), (4, 2), (6, 2)], [(0, 4), (4, 2), (6, 2)],
            [(0, 1), (1, 1), (2, 2), (4, 4)], [(0, 3), (3, 3), (6, 2)], [(0, 6), (6, 1), (7, 1)]],
    "3/4": [[(0, 4), (4, 2)], [(0, 2), (2, 2), (4, 2)], [(0, 3), (3, 1), (4, 2)], [(0, 2), (2, 1), (3, 1), (4, 2)]],
    "6/8": [[(0, 3), (3, 2), (5, 1)], [(0, 2), (2, 1), (3, 3)], [(0, 1), (1, 1), (2, 1), (3, 3)], [(0, 5), (5, 1)]],
    "12/8": [[(0, 3), (3, 2), (5, 1), (6, 6)], [(0, 2), (2, 1), (3, 3), (6, 3), (9, 3)],
             [(0, 5), (5, 1), (6, 3), (9, 2), (11, 1)], [(0, 3), (3, 3), (6, 5), (11, 1)]],
}
CADENCE = {"4/4": [(0, 6)], "3/4": [(0, 5)], "6/8": [(0, 5)], "12/8": [(0, 9)]}
CONTOURS = [[0, 1, 2, 1], [0, -1, -2, -1], [0, 2, 1, 0], [0, 1, -1, 0], [0, -1, 1, 2], [0, 2, 3, 2], [0, 0, 1, -1]]

# ostinati: (pulse, accent); 16ths are half pulses
OSTINATI = {
    "4/4": [[(i * 0.5, 1.0 if i in (0, 3, 6, 8, 11, 14) else 0.55) for i in range(16)],        # 3+3+2 ×2 in 16ths
            [(i * 0.5, 1.0 if i % 4 == 0 else 0.6) for i in range(16)],
            [(0, 1), (1.5, 0.8), (3, 1), (4, 1), (5.5, 0.8), (7, 0.9)]],
    "3/4": [[(i * 0.5, 1.0 if i % 4 == 0 else 0.55) for i in range(12)]],
    "6/8": [[(0, 1), (1, .55), (2, .7), (3, .95), (4, .55), (5, .7)], [(0, 1), (2, .7), (3, .95), (5, .7)]],
    "12/8": [[(g + k, (1.0 if k == 0 else 0.6 if k == 2 else 0.5)) for g in (0, 3, 6, 9) for k in range(3)],
             [(g, 1.0) for g in (0, 3, 6, 9)] + [(g + 2, 0.7) for g in (0, 3, 6, 9)]],
}

WORDS_A = ["ashen", "hollow", "frozen", "ember", "sunken", "pale", "iron", "forgotten", "silent", "cold", "elder",
           "drowned", "smoke", "bone", "grey", "last", "burning", "wolf", "moonless", "long"]
WORDS_B = ["vigil", "pyre", "hearth", "cathedral", "barrow", "march", "longhouse", "steppe", "crown", "hymn",
           "kingdom", "pass", "lantern", "throne", "fjord", "ride", "ashes", "watch", "gate", "saga"]


class Scale:
    def __init__(self, tonic, cents):
        self.tonic, self.cents, self.n = tonic, list(cents), len(cents)

    def pitch(self, deg):
        o, i = divmod(int(deg), self.n)
        return self.tonic + 12 * o + self.cents[i] / 100

    def near(self, m):
        d0 = int(round((m - self.tonic) / 12 * self.n))
        return min(range(d0 - 3, d0 + 4), key=lambda d: abs(self.pitch(d) - m))

    def chord(self, deg):
        """Triad degrees on `deg` (thirds by scale steps; pentatonic: root, a third if any, fifth)."""
        if self.n == 7:
            return [deg, deg + 2, deg + 4]
        root, out = self.pitch(deg), [deg]
        for want, tol in ((3.5, 0.75), (7.0, 0.6)):
            best = min(range(deg + 1, deg + self.n + 1), key=lambda d: abs(self.pitch(d) - root - want))
            if abs(self.pitch(best) - root - want) <= tol:
                out.append(best)
        return out

    def pcs(self, deg):
        """Chord tones as pitch classes (float semitones mod 12)."""
        return [self.pitch(d) % 12 for d in self.chord(deg)]


class Section:
    def __init__(self, label, start, bars, energy):
        self.label, self.start, self.bars, self.energy = label, start, bars, energy
        self.chords = [0] * bars

    @property
    def end(self):
        return self.start + self.bars


class Track:
    """The whole score of one piece; time in seconds from the track start."""

    def __init__(self, style, meter, p, scale, mode):
        self.style, self.meter, self.p, self.scale, self.mode = style, meter, p, scale, mode
        self.groups = METERS[meter]
        self.pulses = sum(self.groups)
        self.gstart = [int(x) for x in np.cumsum([0] + self.groups[:-1])]
        self.bar_len = p * self.pulses
        self.cb = 2 if self.bar_len < 2.4 else 1           # bars per chord
        self.sections, self.events = [], []
        # optional tempo/meter map (war): per-bar start times (nbars + 1), pulse lengths and groups
        self.starts = self.ps = self.bar_groups = None

    def t(self, bar, pulse):
        if self.starts is None:
            return bar * self.bar_len + pulse * self.p
        b = min(bar, len(self.ps) - 1)
        return self.starts[b] + (bar - b) * self.ps[b] * sum(self.bar_groups[b]) + pulse * self.ps[b]

    def bar_t(self, bar):
        """Start time of a bar (s)."""
        return self.t(bar, 0)

    def groups_of(self, bar):
        return self.groups if self.bar_groups is None else self.bar_groups[min(bar, len(self.bar_groups) - 1)]

    def beat0(self, bar):
        """Beats elapsed before this bar (a beat = one group)."""
        if self.bar_groups is None:
            return bar * len(self.groups)
        return self.beat_cum[bar]

    def bpm(self, bar):
        if self.ps is None:
            return 60 * len(self.groups) / self.bar_len
        return 30.0 / self.ps[min(bar, len(self.ps) - 1)]       # a quarter note = two eighth-note pulses

    def meter_of(self, bar):
        if self.bar_groups is None:
            return self.meter
        g = self.groups_of(bar)
        return "4/4" if g == [2, 2, 2, 2] else f"{sum(g)}/8"

    def add(self, t, inst, m, dur, vel, **art):
        self.events.append(Note(max(0.0, t), inst, m, dur, float(np.clip(vel, 0.02, 1.0)), **art))

    def section_at(self, bar):
        for s in self.sections:
            if s.start <= bar < s.end:
                return s
        return self.sections[-1]


def _fit(inst, m, center=None):
    c = ORCHESTRA[inst]
    center = (c.low + c.high) / 2 if center is None else center
    while m < center - 6:
        m += 12
    while m > center + 6:
        m -= 12
    while m < c.low:
        m += 12
    while m > c.high:
        m -= 12
    return m


class Writer:
    def __init__(self, tr, rng):
        self.tr, self.r, self.sc = tr, rng, tr.scale
        self.voicing = {}

    def j(self, sd):
        return self.r.normal(0, sd)

    # ── harmony ──────────────────────────────────────────────────────────────
    def chords(self, sec, still=False):
        tr = self.tr
        if still:
            return [0] * sec.bars
        if self.sc.n == 5:
            prog = PROGS5[int(self.r.integers(len(PROGS5)))]
        else:
            ps = PROGS7.get(tr.mode, PROGS7["aeolian"])
            prog = ps[int(self.r.integers(len(ps)))]
        return [prog[(b // tr.cb) % len(prog)] for b in range(sec.bars)]

    def voice(self, deg, lo=52, hi=76, n=3):
        """Upper voices for a chord: n chord tones within [lo, hi], each moving as little as possible from the
        previous voicing in the same register (voice leading); the bass is separate."""
        key = (lo, hi, n)
        prev = self.voicing.get(key)
        pcs = self.sc.pcs(deg)
        cands = sorted(m for pc in pcs for o in range(2, 9) for m in [pc + 12 * o] if lo <= m <= hi)
        best, cost = None, 1e9
        for combo in itertools.combinations(cands, n):
            if len({round(c % 12, 1) for c in combo}) < min(n, len(pcs)):
                continue
            if prev is None:
                c = abs(np.mean(combo) - (lo + hi) / 2)
            else:
                c = sum(abs(a - b) for a, b in zip(combo, prev))
            if c < cost:
                best, cost = combo, c
        if best is None:                                   # register too narrow for distinct tones
            best = tuple(sorted(cands[:n])) if len(cands) >= n else tuple(cands)
        self.voicing[key] = list(best)
        return list(best)

    # ── sustained parts ──────────────────────────────────────────────────────
    def pads(self, sec, inst_ranges, vel, art=None, swell=0.5, every=None):
        """Voice-led chords. inst_ranges: [(inst, lo, hi, voices)]; each instrument gets its slice."""
        tr = self.tr
        every = every or tr.cb
        b = sec.start
        while b < sec.end:
            deg = sec.chords[b - sec.start]
            nb = min(every, sec.end - b)
            dur = nb * tr.bar_len * 0.98
            for inst, lo, hi, nv in inst_ranges:
                for m in self.voice(deg, lo, hi, nv):
                    a = dict(art or {})
                    a.setdefault("swell", swell)
                    tr.add(tr.t(b, 0) + abs(self.j(0.01)), inst, m, dur, vel * self.r.uniform(0.9, 1.0), **a)
            b += nb

    def roots(self, sec, inst, vel, octave_center=None, every=None, art=None):
        tr = self.tr
        every = every or tr.cb
        c = ORCHESTRA[inst]
        center = octave_center or (c.low + 8)
        b = sec.start
        while b < sec.end:
            nb = min(every, sec.end - b)
            m = _fit(inst, self.sc.pitch(sec.chords[b - sec.start]), center)
            tr.add(tr.t(b, 0), inst, m, nb * tr.bar_len * 0.98, vel, **dict(art or {"swell": 0.4}))
            b += nb

    def drone(self, sec, inst, vel, fifth=False, every_s=7.5, **art):
        tr = self.tr
        L = max(1, int(round(every_s / tr.bar_len)))
        c = ORCHESTRA[inst]
        root = _fit(inst, self.sc.pitch(0), c.low + 7)
        b = sec.start
        while b < sec.end:
            n = min(L, sec.end - b)
            dur = n * tr.bar_len - (0.6 if inst == "voice" else 0.08)
            tr.add(tr.t(b, 0) + abs(self.j(0.03)), inst, root, dur, vel * self.r.uniform(0.92, 1.0),
                   **dict({"swell": 0.25}, **art))
            if fifth:
                tr.add(tr.t(b, 0) + 0.05, inst, root + 7.02, dur, vel * 0.7, **dict({"swell": 0.3}, **art))
            b += n

    # ── rhythm ───────────────────────────────────────────────────────────────
    def ostinato(self, sec, insts, vel, pattern=None, octaves=(0,), crescendo=False):
        """Spiccato chord-root ostinato with accents, doubled across instruments and octaves."""
        tr = self.tr
        pats = OSTINATI[tr.meter]
        pat = pattern if pattern is not None else pats[int(self.r.integers(len(pats)))]
        for i, b in enumerate(range(sec.start, sec.end)):
            deg = sec.chords[i]
            v_bar = vel * ((0.7 + 0.3 * i / max(1, sec.bars - 1)) if crescendo else 1.0)
            for inst in insts:
                base = _fit(inst, self.sc.pitch(deg), ORCHESTRA[inst].low + 9)
                for pulse, acc in pat:
                    for o in octaves:
                        tr.add(tr.t(b, pulse) + self.j(0.002), inst, base + 12 * o, tr.p * 0.5, v_bar * acc,
                               art="spic")
        return pat

    def stabs(self, sec, inst, vel, pattern, lo=50, hi=70, nv=3):
        """Short brass chords on the ostinato's accents."""
        tr = self.tr
        for i, b in enumerate(range(sec.start, sec.end)):
            chord = self.voice(sec.chords[i], lo, hi, nv)
            for pulse, acc in pattern:
                if acc >= 0.95:
                    for m in chord:
                        tr.add(tr.t(b, pulse) + self.j(0.003), inst, m, tr.p * 0.9, vel * acc)

    def arpeggio(self, sec, inst, vel, lo=48, hi=79, pattern=(0, 1, 2, 3, 2, 1), step=1.0, ring=1.5):
        """A steady broken-chord figure (the same shape every bar, so it grooves)."""
        tr = self.tr
        for i, b in enumerate(range(sec.start, sec.end)):
            chord = self.sc.chord(sec.chords[i])
            base = self.sc.near(_fit(inst, self.sc.pitch(chord[0]), lo + 5))
            tones = [base + (c - chord[0]) + self.sc.n * o for o in range(3) for c in chord]
            k, t = 0, 0.0
            while t < tr.pulses - 1e-6:
                m = self.sc.pitch(tones[pattern[k % len(pattern)]])
                while m > hi:
                    m -= 12
                acc = 1.0 if any(abs(t - g) < 1e-6 for g in tr.gstart) else 0.72
                tr.add(tr.t(b, t) + self.j(0.004), inst, m, ring, vel * acc * self.r.uniform(0.9, 1.0))
                t += step
                k += 1

    def strum(self, sec, inst, vel, pattern):
        """Strummed root+fifth double stops (dombra / lyre) on a fixed stroke pattern [(pulse, 'D'|'U', acc)]."""
        tr = self.tr
        for i, b in enumerate(range(sec.start, sec.end)):
            deg = sec.chords[i]
            low = _fit(inst, self.sc.pitch(deg), ORCHESTRA[inst].low + 6)
            top = low + 7.0
            for k, (pulse, d, acc) in enumerate(pattern):
                nxt = pattern[k + 1][0] if k + 1 < len(pattern) else tr.pulses
                order = (low, top) if d == "D" else (top, low)
                for s, m in enumerate(order):
                    tr.add(tr.t(b, pulse) + s * 0.011 + self.j(0.002), inst, m, (nxt - pulse) * tr.p,
                           vel * acc, bright=0.9 if d == "D" else 1.2)

    # ── melody ───────────────────────────────────────────────────────────────
    def theme(self):
        """A 4-bar question and a 4-bar answer built from two rhythmic motifs and a contour."""
        tr, r = self.tr, self.r
        mots = MOTIFS[tr.meter]
        A, B = (mots[int(i)] for i in r.choice(len(mots), 2, replace=False))
        cont = CONTOURS[int(r.integers(len(CONTOURS)))]
        seq = int(r.choice([1, -1, 2]))
        start = int(r.choice([0, 2, 4])) if self.sc.n == 7 else int(r.choice([0, 1, 2]))

        def phrase(end_deg, s0):
            out = []
            for bar, (mot, shift) in enumerate(((A, 0), (A, seq), (B, seq + 1))):
                for k, (p, ln) in enumerate(mot):
                    out.append((bar, p, ln, s0 + shift + cont[k % len(cont)]))
            for p, ln in CADENCE[tr.meter]:
                out.append((3, p, ln, end_deg))
            return out
        q = phrase(int(r.choice([4, 1, 2])) if self.sc.n == 7 else int(r.choice([2, 3])), start)
        a = phrase(0, start + int(r.choice([-1, 0, 1])))
        return q, a

    def vary(self, ph):
        out = []
        for bar, p, ln, d in ph:
            if bar == 2 and self.r.random() < 0.5:
                d += int(self.r.choice([-1, 1]))
            out.append((bar, p, ln, d))
        return out

    def melody(self, sec, inst, phrases, vel, octave=0, harmony=0, double=None, extra=None, offset=0):
        """Phrases (4 bars each) laid end to end; strong beats snap to the bar's chord tones; ornaments by
        instrument. `double`: another instrument in unison/octave (e.g. horns under violins)."""
        tr, sc, r = self.tr, self.sc, self.r
        c = ORCHESTRA[inst]
        degs = [d + harmony for ph in phrases for *_, d in ph]
        mid = (c.low + c.high) / 2 - 2
        cands = [sc.near(_fit(inst, sc.pitch(0), mid)) + k * sc.n for k in (-1, 0, 1)]
        spill = lambda bd: max(0.0, c.low - sc.pitch(bd + min(degs))) + max(0.0, sc.pitch(bd + max(degs)) - c.high)
        base = min(cands, key=lambda bd: (spill(bd), abs(sc.pitch(bd + (min(degs) + max(degs)) // 2) - mid)))
        base += octave * sc.n
        bar0, prev = sec.start + offset, None
        for ph in phrases:
            if bar0 >= sec.end:
                break
            L = len(ph)
            for k, (bar, p, ln, d) in enumerate(ph):
                b = bar0 + bar
                if b >= sec.end:
                    break
                deg = base + d + harmony
                if p in tr.gstart or k == L - 1:                         # strong beat: a chord tone
                    chord = sc.chord(sec.chords[b - sec.start])
                    deg = min((x + sc.n * o for x in chord for o in range(-3, 4)), key=lambda x: abs(x - deg))
                m = sc.pitch(deg)
                while m > c.high:
                    m -= 12
                while m < c.low:
                    m += 12
                dur = ln * tr.p * (0.96 if k < L - 1 else 0.85)
                v = vel * (0.85 + 0.2 * np.sin(np.pi * min(1, k / max(1, L - 1)))) * r.uniform(0.93, 1.0)
                art = dict(self.ornament(inst, m, prev, dur, k == 0, k == L - 1), **(extra or {}))
                tr.add(tr.t(b, p) + self.j(0.03 if extra is not None else 0.005), inst, m, dur, v, **art)
                if double:
                    di, do = double
                    tr.add(tr.t(b, p) + self.j(0.005), di, _fit(di, m + 12 * do, m + 12 * do), dur, v * 0.8)
                prev = m
            bar0 += 4

    def ornament(self, inst, m, prev, dur, first, last):
        r, art = self.r, {}
        up = self.sc.pitch(self.sc.near(m) + 1) - m
        if up <= 0.3:
            up = self.sc.pitch(self.sc.near(m) + 2) - m
        leap = prev is not None and abs(prev - m) >= 2
        if inst in ("khuur", "tagelharpa"):
            if leap and r.random() < 0.6:
                art.update({"from": prev, "glide": r.uniform(0.07, 0.13)})
            if last and dur > 0.8 and r.random() < 0.3:
                art["trill"] = (up, r.uniform(6.5, 8.5), dur * 0.45)
        elif inst in ("cellos", "violins", "violas"):
            if leap and abs(prev - m) <= 7 and r.random() < 0.35:
                art.update({"from": prev, "glide": 0.1})
        elif inst in ("flute", "willow"):
            if dur > 0.4 and r.random() < 0.18:
                art["grace"] = [(up, 0.05)]
        elif inst == "ney":
            if first or leap:
                art["scoop"] = r.uniform(50, 100)
        elif inst.startswith("choir"):
            art["vowels"] = [str(r.choice(["a", "o", "a", "e"]))]
        elif inst == "hurdy":
            if r.random() < 0.15 and dur > 0.3:
                art["grace"] = [(up, 0.04)]
        return art

    # ── percussion ───────────────────────────────────────────────────────────
    def hit(self, b, pulse, sound, v, pan=0.0, m=0.0):
        self.tr.add(self.tr.t(b, pulse) + self.j(0.002), "drum", m, 1.0, v, sound=sound, pan=pan)

    def groove(self, sec, vel, kit, crescendo=False, fill=True):
        tr, e = self.tr, sec.energy
        for i, b in enumerate(range(sec.start, sec.end)):
            v = vel * ((0.65 + 0.35 * i / max(1, sec.bars - 1)) if crescendo else 1.0)
            last = fill and b == sec.end - 1 and sec.bars > 2
            if kit == "epic44":                    # taiko in 3+3+2 with the ostinato
                for pulse, s, a in [(0, "taiko", 1.0), (1.5, "taiko_mid", 0.6), (3, "taiko", 0.85),
                                    (4, "taiko", 0.95), (5.5, "taiko_mid", 0.6), (7, "taiko", 0.8)]:
                    self.hit(b, pulse, s, v * a)
                if e > 0.7:
                    for pulse in (2, 6):
                        self.hit(b, pulse, "taiko_rim", v * 0.45, pan=0.2)
                if last:
                    for k in range(8):
                        self.hit(b, 4 + k * 0.5, "taiko_mid", v * (0.5 + 0.06 * k))
            elif kit == "epic_slow":               # half-time: big hits on 1 and the 'and' of 3
                self.hit(b, 0, "taiko", v)
                self.hit(b, tr.pulses * 0.625, "taiko", v * 0.75)
                if e > 0.8:
                    self.hit(b, tr.pulses / 2, "taiko_mid", v * 0.6)
            elif kit == "march68":
                for g in tr.gstart:
                    self.hit(b, g, "taiko", v * (1.0 if g == 0 else 0.85))
                    self.hit(b, g + 2, "taiko_mid", v * 0.55)
                if e > 0.7:
                    self.hit(b, tr.gstart[-1] + 1, "taiko_rim", v * 0.4, pan=0.2)
            elif kit == "frame68":                 # campfire: frame drum DUM . da DUM . da
                for g in tr.gstart:
                    self.hit(b, g, "frame", v * (1.0 if g == 0 else 0.8), pan=-0.1)
                    self.hit(b, g + 2, "frame_rim", v * 0.45, pan=0.15)
                if e > 0.6:
                    self.hit(b, 0, "taiko", v * 0.55)
            elif kit == "gallop":                  # steppe: shaman drum DUM-da on each group, hooves
                for gi, g in enumerate(tr.gstart):
                    self.hit(b, g, "shaman", v * (1.0 if gi % 2 == 0 else 0.8))
                    self.hit(b, g + 2, "frame", v * 0.5)
                    if e > 0.5:
                        for k, a in ((0, 0.55), (1, 0.35), (2, 0.7)):
                            self.hit(b, g + k, "hoof", v * a * 0.7, pan=0.35)
                if e > 0.8:
                    self.hit(b, 0, "taiko", v * 0.8)
                    self.hit(b, tr.gstart[2], "taiko", v * 0.7)
            elif kit == "heartbeat":
                self.hit(b, 0, "frame", v * 0.8)
                self.hit(b, 0.7, "frame", v * 0.45)

    def anvils(self, sec, vel, pulses):
        for b in range(sec.start, sec.end):
            for p in pulses:
                self.hit(b, p, "anvil", vel, pan=0.3)

    def timp(self, b, vel, deg=0, roll=0.0, pulse=0):
        m = self.sc.pitch(deg)
        while m > 50:
            m -= 12
        while m < 38:
            m += 12
        self.tr.add(self.tr.t(b, pulse), "timpani", m, 3.0, vel, roll=roll)

    def tamtam(self, b, vel):
        self.hit(b, 0, "tamtam", vel)

    def swell(self, b, vel):
        """A rising cymbal swell over the bar before `b`."""
        tr = self.tr
        if b > 0:
            tr.add(tr.t(b - 1, 0), "drum", 0, tr.bar_len, vel, sound="swell")

    def bell(self, b, vel, pulse=0):
        self.hit(b, pulse, "bell", vel, pan=0.3)

    # ── folk textures ────────────────────────────────────────────────────────
    def hurdy(self, sec, vel, buzz=0.0):
        """Hurdy-gurdy drones (tonic and fifth) re-bowed every ~2 bars, and the trompette buzzing on the wheel
        strokes."""
        tr = self.tr
        if vel > 0:
            self.drone(sec, "hurdy", vel * 0.6, fifth=True, every_s=4.0, part="drone")
        if buzz:
            m = _fit("buzz", self.sc.pitch(0), 50)
            strokes = [(tr.p * g, 1.0 if g == 0 else 0.75) for g in tr.gstart] + \
                      [(tr.p * (g + 2), 0.5) for g in tr.gstart if tr.groups[0] == 3]
            for b in range(sec.start, sec.end):
                tr.add(tr.t(b, 0), "buzz", m, tr.bar_len, buzz, strokes=strokes)

    def sygyt(self, sec, vel):
        tr = self.tr
        hs = [6, 8, 9, 10, 12] if any(abs(c - 400) < 30 for c in self.sc.cents) else [6, 7, 8, 12, 14]
        L = max(1, int(round(7.0 / tr.bar_len)))
        root = _fit("voice", self.sc.pitch(0), 45)
        motif = [hs[int(i)] for i in self.r.integers(0, len(hs), 6)]
        b = sec.start
        while b < sec.end:
            n = min(L, sec.end - b)
            dur = n * tr.bar_len - 0.7
            st, t, k = [(0.0, 8)], 0.6, 0
            while t < dur - 0.4:
                st.append((t, motif[k % len(motif)]))
                t += tr.p * tr.groups[k % len(tr.groups)] * int(self.r.choice([1, 2]))
                k += 1
            tr.add(tr.t(b, 0) + 0.05, "voice", root, dur, vel, style="sygyt", harmonics=st, vowels=["ö", "u"])
            b += n

    def jaw(self, sec, vel):
        tr = self.tr
        m = _fit("jaw", self.sc.pitch(0), 46)
        hits = [g + k for g in tr.gstart for k in ((0, 2) if tr.groups[0] == 3 else (0, 1))]
        hs = [6, 8, 9, 10, 12] if any(abs(c - 400) < 30 for c in self.sc.cents) else [6, 7, 8, 10, 12]
        riff = [hs[int(i)] for i in self.r.integers(0, len(hs), len(hits))]
        for b in range(sec.start, sec.end):
            tr.add(tr.t(b, 0), "jaw", m, tr.bar_len, vel,
                   plucks=[(tr.p * h, 1.0 if h in tr.gstart else 0.7) for h in hits],
                   mouth=[(tr.p * h, riff[k]) for k, h in enumerate(hits)])


# ════════════════════════════════════════════════════════════════════════════
#  the mood: alone at a fire on a snowy mountain
# ════════════════════════════════════════════════════════════════════════════

STYLES = {  # meters, pulse (eighth, s), modes, tonic range (MIDI), room, fire, wind, level trim
    "hearth": dict(meters=["3/4", "6/8"], p=(0.46, 0.56), tonic=(38, 45), reverb="mountain", fire=1.0, wind=0.55,
                   trim=0.72, modes=["aeolian", "dorian", "minor pentatonic"]),
    "snowfall": dict(meters=["4/4", "3/4"], p=(0.5, 0.6), tonic=(36, 43), reverb="mountain", fire=0.55, wind=1.0,
                     trim=0.72, modes=["aeolian", "phrygian", "dorian"]),
    "soul": dict(meters=["4/4", "3/4"], p=(0.5, 0.6), tonic=(38, 44), reverb="mountain", fire=0.8, wind=0.75,
                 trim=0.72, modes=["minor pentatonic", "aeolian", "suspended pentatonic"]),
}
STYLES["ritual"] = dict(meters=["6/8", "4/4"], p=(0.25, 0.3), tonic=(36, 43), reverb="mountain", fire=1.0,
                        wind=0.6, trim=0.85, modes=["minor pentatonic", "phrygian", "aeolian"])
STYLE_NAMES = {"hearth": "by the fire", "snowfall": "snowfall", "soul": "alone", "ritual": "drum circle"}
WEATHER_ODDS = {  # each track's weather (the visuals follow it): clear night, falling snow, or a storm
    "hearth": {"clear": 0.3, "snowfall": 0.5, "storm": 0.2},
    "snowfall": {"clear": 0.1, "snowfall": 0.6, "storm": 0.3},
    "soul": {"clear": 0.5, "snowfall": 0.3, "storm": 0.2},
    "ritual": {"clear": 0.2, "snowfall": 0.4, "storm": 0.4},
}
# war: only on request (^w), never drawn by the radio. Its tempo comes from its own map (write_war), not `p`.
STYLES["war"] = dict(meters=["4/4"], p=(0.17, 0.25), tonic=(36, 41), reverb="mountain", verb=0.55, fire=1.6, drum_gain=2.5, big_gain=2.2, duck=(6.0, 0.85, 3.2),
                     # the voices at the front: louder, drier, centred, not ducked, a presence lift (2026-11-25)
                     stage={"choir_b": (-0.1, 0.5, 0.15), "choir_t": (0.1, 0.5, 0.15), "choir_a": (-0.15, 0.45, 0.18),
                            "choir_s": (0.15, 0.45, 0.18), "voice": (0.0, 0.65, 0.12)},
                     duck_skip=("choir_b", "choir_t", "choir_a", "choir_s", "voice"), presence=(7.5, 2800.0, 2.0),
                     wind=0.4, trim=0.62, lp=15000.0, modes=["phrygian", "phrygian dominant", "harmonic minor"])
STYLE_NAMES["war"] = "war"
WEATHER_ODDS["war"] = {"storm": 1.0}
HIDDEN = {"war"}
LONE_PROGS7 = [[0, 0, 5, 5], [0, 5, 0, 6], [0, 3, 0, 5], [0, 0, 6, 5], [0, 5, 3, 0]]
LONE_PROGS5 = [[0, 0, 3, 0], [0, 3, 0, 4], [0, 0, 4, 3]]


def plan(tr, spec):
    start = 0
    for label, bars, energy in spec:
        tr.sections.append(Section(label, start, bars, energy))
        start += bars
    tr.nbars = start


class Lonely(Writer):
    def chords(self, sec, still=False):
        tr = self.tr
        if still:
            return [0] * sec.bars
        ps = LONE_PROGS5 if self.sc.n == 5 else LONE_PROGS7
        prog = ps[int(self.r.integers(len(ps)))]
        per = max(2, int(round(7.0 / tr.bar_len)))                   # a chord lasts ~6–12 s
        return [prog[(b // per) % len(prog)] for b in range(sec.bars)]

    def pedal(self, sec, inst, vel, every_s=9.0, octave=0, **art):
        """A drone on the tonic that never stops: long notes overlapping so re-bowing / breathing is hidden."""
        tr = self.tr
        c = ORCHESTRA[inst]
        root = _fit(inst, self.sc.pitch(0), c.low + 6) + 12 * octave
        L = max(1, int(round(every_s / tr.bar_len)))
        b = sec.start
        while b < sec.end:
            n = min(L, sec.end - b)
            tr.add(tr.t(b, 0) - 0.4 + abs(self.j(0.1)), inst, root, n * tr.bar_len + 1.2,
                   vel * self.r.uniform(0.85, 1.0), **dict({"swell": 0.35, "attack": 1.2}, **art))
            b += n

    def runs(self, sec, max_s=9.0):
        """(bar, length in bars, degree) for each stretch of one chord. Stretches longer than ~9 s are cut into
        pieces (a bow change, a breath): long notes cost the most to render, and one 40 s note would land on a
        single bar."""
        b, out = sec.start, []
        cap = max(1, int(round(max_s / self.tr.bar_len)))
        while b < sec.end:
            deg = sec.chords[b - sec.start]
            n = 1
            while b + n < sec.end and sec.chords[b + n - sec.start] == deg and n < cap:
                n += 1
            out.append((b, n, deg))
            b += n
        return out

    def bassline(self, sec, inst, vel, **art):
        """The chord roots, one long note per chord."""
        tr = self.tr
        c = ORCHESTRA[inst]
        for b, n, deg in self.runs(sec):
            m = _fit(inst, self.sc.pitch(deg), c.low + 8)
            tr.add(tr.t(b, 0) + abs(self.j(0.04)), inst, m, n * tr.bar_len * 0.99 + 0.3, vel,
                   **dict({"swell": 0.4, "attack": 0.6}, **art))

    def warm_pads(self, sec, parts, vel, **art):
        """Voice-led chords held for the whole length of each chord."""
        tr = self.tr
        for b, n, deg in self.runs(sec):
            for inst, lo, hi, nv in parts:
                for m in self.voice(deg, lo, hi, nv):
                    tr.add(tr.t(b, 0) + abs(self.j(0.06)), inst, m, n * tr.bar_len + 0.5,
                           vel * self.r.uniform(0.85, 1.0), **dict({"swell": 0.5, "attack": 0.9}, **art))

    def sparse_theme(self):
        """A lonely phrase: two to four long notes over two bars, then two bars of silence; its answer comes
        back to the tonic. Returned in melody()'s format: (bar, pulse, length, degree)."""
        tr, r, n = self.tr, self.r, self.sc.n
        P = tr.pulses

        def phrase(end_deg):
            k = int(r.choice([2, 3, 3, 4]))
            lens = np.maximum(np.round(r.dirichlet(np.ones(k)) * (2 * P - 1)), 2)
            d = int(r.choice([0, 2, 4])) if n == 7 else int(r.choice([0, 1, 2]))
            out, t = [], float(r.choice([0, 1]))
            for i, ln in enumerate(lens):
                if t >= 2 * P - 1:
                    break
                ln = min(ln, 2 * P - t)
                out.append((int(t // P), t % P, ln, end_deg if i == len(lens) - 1 else d))
                t += ln
                d += int(r.choice([-1, -1, 1, 2, -2, 0]))
            return out
        return phrase(int(r.choice([4, 2, 1])) if n == 7 else int(r.choice([2, 3]))), phrase(0)

    def embers(self, sec, inst, vel, density=0.12):
        """Sparse plucked chord tones, like sparks rising from the fire."""
        tr, sc = self.tr, self.sc
        c = ORCHESTRA[inst]
        for i, b in enumerate(range(sec.start, sec.end)):
            chord = sc.chord(sec.chords[i])
            for pulse in range(tr.pulses):
                if self.r.random() < density:
                    d = int(self.r.choice(chord)) + sc.n * int(self.r.choice([1, 2]))
                    m = sc.pitch(sc.near(_fit(inst, sc.pitch(0), c.high - 14)) + d)
                    while m > c.high:
                        m -= 12
                    art = {"bend": [(0, -100), (0.12, 0), (1, 0)]} if inst == "yatga" and self.r.random() < 0.4 else {}
                    tr.add(tr.t(b, pulse) + self.j(0.05), inst, m, 3.0, vel * self.r.uniform(0.5, 1.0), **art)

    # ── fuller low end ──────────────────────────────────────────────────────
    def walking_bass(self, sec, inst, vel, **art):
        """Chord roots held for each chord, with a passing note on the last beat that walks into the next
        chord's root (a slow, singing bass line rather than a static one)."""
        tr, sc = self.tr, self.sc
        c = ORCHESTRA[inst]
        runs = self.runs(sec)
        beat = tr.groups[-1]
        for i, (b, n, deg) in enumerate(runs):
            m = _fit(inst, sc.pitch(deg), c.low + 8)
            nxt = runs[i + 1][2] if i + 1 < len(runs) else None
            if nxt is not None and nxt != deg:
                tgt = _fit(inst, sc.pitch(nxt), m)
                step = sc.near(tgt) + (1 if tgt < m else -1)            # approach from the side we come from
                hold = n * tr.bar_len - beat * tr.p
                tr.add(tr.t(b, 0) + abs(self.j(0.03)), inst, m, hold + 0.1, vel, **dict({"swell": 0.4, "attack": 0.5}, **art))
                tr.add(tr.t(b + n, 0) - beat * tr.p + self.j(0.02), inst, sc.pitch(step), beat * tr.p + 0.15, vel * 0.85,
                       **dict({"attack": 0.15}, **art))
            else:
                tr.add(tr.t(b, 0) + abs(self.j(0.03)), inst, m, n * tr.bar_len + 0.2, vel,
                       **dict({"swell": 0.4, "attack": 0.5}, **art))

    def low_counter(self, sec, inst, vel, **art):
        """A slow low countermelody on the chords' thirds and fifths, moving by the smallest step."""
        tr, sc = self.tr, self.sc
        c = ORCHESTRA[inst]
        center = c.low + 14
        prev = None
        for b, n, deg in self.runs(sec):
            chord = sc.chord(deg)
            cands = [_fit(inst, sc.pitch(d), center) for d in (chord[1:] or chord)]
            m = min(cands, key=lambda x: abs(x - prev)) if prev is not None else cands[0]
            a = dict({"swell": 0.5, "attack": 0.4}, **art)
            if prev is not None and abs(prev - m) >= 2 and self.r.random() < 0.4:
                a.update({"from": prev, "glide": 0.18})
            tr.add(tr.t(b, 0) + abs(self.j(0.05)), inst, m, n * tr.bar_len + 0.3, vel * self.r.uniform(0.9, 1), **a)
            prev = m

    def heartbeat_bass(self, sec, inst, vel):
        """A soft plucked low pulse, lub-dub, on the chord root (pizzicato basses)."""
        tr, sc = self.tr, self.sc
        c = ORCHESTRA[inst]
        for i, b in enumerate(range(sec.start, sec.end)):
            m = _fit(inst, sc.pitch(sec.chords[i]), c.low + 6)
            tr.add(tr.t(b, 0) + self.j(0.01), inst, m, 1.2, vel, art="pizz")
            tr.add(tr.t(b, min(1.5, tr.pulses / 4)) + self.j(0.01), inst, m, 0.9, vel * 0.55, art="pizz")

    def rolled(self, sec, inst, vel, lo=40, hi=67):
        """A rolled chord (low to high) at every chord change."""
        tr = self.tr
        for b, n, deg in self.runs(sec):
            tones = [lo - 12 + 0.0] + self.voice(deg, lo, hi, 4)
            root = _fit(inst, self.sc.pitch(deg), lo + 2)
            tones = [root] + [m for m in tones[1:] if m > root]
            for k, m in enumerate(tones):
                tr.add(tr.t(b, 0) + 0.07 * k + self.j(0.01), inst, m, n * tr.bar_len, vel * (1 - 0.08 * k))

    # ── a lead that sings ───────────────────────────────────────────────────
    LYRIC = {
        8: [[(0, 6), (6, 2)], [(0, 4), (4, 2), (6, 2)], [(0, 3), (3, 1), (4, 4)], [(0, 2), (2, 6)]],
        6: [[(0, 4), (4, 2)], [(0, 3), (3, 1), (4, 2)], [(0, 2), (2, 4)], [(0, 3), (3, 2), (5, 1)]],
    }

    def lyric_theme(self):
        """Four-bar phrases: three bars that sing, one that breathes. A leap up to the peak early on, then a
        stepwise fall, and a sigh at the cadence (the step above, leaning, then the resolution). The
        question ends open, the answer comes home to the tonic."""
        tr, r, n = self.tr, self.r, self.sc.n
        P = tr.pulses
        pats = self.LYRIC.get(P, self.LYRIC[6 if P % 3 == 0 else 8])

        def phrase(end_deg, start_deg):
            rhythm = []
            for bar in (0, 1):
                for p, ln in pats[int(r.integers(len(pats)))]:
                    rhythm.append((bar, p, ln))
            if r.random() < 0.6:                                     # the sigh: lean, then resolve
                rhythm += [(2, 0, P // 2), (2, P // 2, P // 2 + P // 3)]
            else:
                rhythm += [(2, 0, P + P // 3)]
            k = len(rhythm)
            leap = int(r.choice([3, 4, 4, 5]))
            peak_at = int(r.integers(1, max(2, k // 2) + 1))
            degs, d = [], start_deg
            for i in range(k):
                if i == peak_at:
                    d = start_deg + leap
                elif i > peak_at:
                    remaining = k - 1 - i
                    target = end_deg + (1 if remaining == 1 else 0)
                    if remaining == 0:
                        d = end_deg
                    elif d > target:
                        d -= int(r.choice([1, 1, 2])) if d - target > 2 else 1
                    elif d < target:
                        d += 1
                degs.append(d)
            if len(rhythm) >= 2 and rhythm[-2][0] == 2:
                degs[-2] = end_deg + 1                               # the leaning note
            return [(b, p, ln, dg) for (b, p, ln), dg in zip(rhythm, degs)]
        s0 = int(r.choice([0, 2])) if n == 7 else int(r.choice([0, 1]))
        q = phrase(int(r.choice([1, 4])) if n == 7 else int(r.choice([1, 3])), s0)
        a = phrase(0, s0 + int(r.choice([0, 1])))
        return q, a

    # ── colours: the rest of the orchestra, kept small, far and quiet ──────────
    def distant_calls(self, sec, inst, vel, phrases, octave=0):
        """Short calls (the first notes of the theme) in the bar where the lead breathes, as if answered from
        across the valley."""
        frags = []
        P = self.tr.pulses
        for ph in phrases:
            notes = [n for n in ph if n[0] == 0][:2] or ph[:1]
            frag, t = [], 0.0
            for k, (_, _, ln, d) in enumerate(notes):
                L = P * 0.5 if k < len(notes) - 1 else P * 0.9
                frag.append((0, t, L, d))
                t += L
            frags.append(frag)
        self.melody(sec, inst, frags, vel, octave=octave, extra={"swell": 0.4, "attack": 0.25}, offset=3)

    def air(self, sec, vel):
        """Violins, very high and very soft, bowed in tremolo over the fingerboard: cold air moving."""
        self.warm_pads(sec, [("violins", 76, 91, 2)], vel, art="trem", tasto=True, players=3)

    def ghosts(self, sec, vel):
        """Women's voices far away on 'oo', above everything, barely there."""
        self.warm_pads(sec, [("choir_s", 67, 79, 1), ("choir_a", 60, 72, 1)], vel, vowel="u", players=3)

    def strum_soft(self, sec, inst, vel):
        """A quiet strummed root-and-fifth, down on the beat, up after it."""
        tr = self.tr
        pat = [(g, "D", 1.0) for g in tr.gstart] + [(g + 1, "U", 0.5) for g in tr.gstart]
        self.strum(sec, inst, vel, sorted(pat))


class Ritual(Lonely):
    """Drums around the fire: layers of frame drums, a shaman drum, rattles, clap-sticks and low taiko that
    lock into one pulse and build, with a drone and chanting underneath."""

    # (pulse, sound, accent) per meter. 16ths are half pulses. Every layer locks to the same pulse.
    LAYERS = {
        "6/8": {
            "heart": [(0, "frame", 1.0), (0.5, "frame", 0.45), (3, "frame", 0.8), (3.5, "frame", 0.35)],
            "circle": [(0, "frame", 1.0), (2, "frame_rim", 0.55), (3, "frame", 0.85), (4, "frame_rim", 0.5),
                       (5, "frame_rim", 0.6)],
            "shaman": [(0, "shaman", 1.0), (3, "shaman", 0.8)],
            "rattle": [(k * 0.5, "rattle", 0.75 if k % 6 == 0 else (0.5 if k % 2 == 0 else 0.3)) for k in range(12)],
            "sticks": [(0, "stick", 0.9), (1, "stick", 0.5), (2, "stick", 0.7), (4, "stick", 0.7)],
            "taiko": [(0, "taiko", 1.0), (3, "taiko", 0.7), (5, "taiko_mid", 0.55)],
            "hands": [(0, "doum", 1.0), (1, "tek", 0.5), (2, "tek", 0.7), (3, "doum", 0.8), (4.5, "tek", 0.45),
                      (5, "tek", 0.65)],
            "hooves": [(k, "hoof", 0.7 if k % 3 == 0 else 0.4) for k in range(6)],
            "rims": [(1.5, "taiko_rim", 0.6), (4.5, "taiko_rim", 0.6)],
        },
        "4/4": {
            "heart": [(0, "frame", 1.0), (0.75, "frame", 0.45), (4, "frame", 0.8), (4.75, "frame", 0.35)],
            "circle": [(0, "frame", 1.0), (1.5, "frame_rim", 0.55), (3, "frame", 0.85), (4, "frame", 0.7),
                       (5.5, "frame_rim", 0.55), (7, "frame_rim", 0.6)],                       # 3+3+2
            "shaman": [(0, "shaman", 1.0), (4, "shaman", 0.8), (6, "shaman", 0.5)],
            "rattle": [(k * 0.5, "rattle", 0.75 if k % 4 == 0 else (0.45 if k % 2 == 0 else 0.28)) for k in range(16)],
            "sticks": [(k * 8 / 3, "stick", 0.8 if k == 0 else 0.6) for k in range(3)],          # three over two
            "taiko": [(0, "taiko", 1.0), (3, "taiko_mid", 0.6), (4, "taiko", 0.8), (6.5, "taiko_mid", 0.5)],
            "hands": [(0, "doum", 1.0), (2, "tek", 0.6), (3, "doum", 0.7), (4, "tek", 0.65), (5.5, "tek", 0.45),
                      (6, "doum", 0.75), (7, "tek", 0.5)],
            "hooves": [(k * 0.5, "hoof", 0.7 if k % 4 == 0 else 0.35) for k in range(16)],
            "rims": [(2, "taiko_rim", 0.6), (6, "taiko_rim", 0.6)],
        },
    }

    def drums_layer(self, sec, layer, vel, crescendo=False, every=1, pan=0.0):
        tr = self.tr
        pat = self.LAYERS[tr.meter][layer]
        for i, b in enumerate(range(sec.start, sec.end)):
            if i % every:
                continue
            v = vel * ((0.55 + 0.45 * i / max(1, sec.bars - 1)) if crescendo else 1.0)
            for pulse, snd, acc in pat:
                if layer == "rattle" and self.r.random() < 0.1:
                    continue
                self.hit(b, pulse + self.j(0.003), snd, v * acc * self.r.uniform(0.9, 1.0), pan=pan)

    def hit(self, b, pulse, sound, v, pan=0.0, m=0.0):
        super().hit(b, pulse, sound, min(1.0, v * 1.4), pan, m)       # the drums lead this style

    # Asian percussion layered over the circle: (pulse, sound or (tuned sound, scale degree), accent)
    ASIA = {
        "6/8": {
            "japan": {"light": [(0, "kane", .9), (1, "kane_d", .4), (2, "kane_d", .5), (3, "kane", .7), (4, "kane_d", .4),
                                (5, "kane_d", .5)],
                      "main": [(k * 0.5, "shime", .95 if k % 6 == 0 else (.6 if k % 2 == 0 else .38)) for k in range(12)]},
            "korea": {"light": [(0, "kkwaeng", .55), (1, "kkwaeng_d", .3), (2, "kkwaeng_d", .35), (3, "kkwaeng", .45),
                                (4.5, "kkwaeng_d", .3), (5, "kkwaeng_d", .35)],
                      "main": [(0, "kung", 1.), (0, "deok", .7), (2, "deok", .55), (3, "kung", .75), (4, "deok", .5),
                               (5, "deok", .7)]},
            "china": {"light": [(0, ("block", 0), .8), (1, ("block", 2), .5), (2, ("block", 1), .6), (3, ("block", 3), .7),
                                (4, ("block", 2), .5), (5, ("block", 1), .55)],
                      "main": [(0, "bangu", .8), (1.5, "bangu", .4), (2, "bangu", .5), (3, "bangu", .7), (4.5, "bangu", .4),
                               (5, "bangu", .5)]},
            "india": {"light": [(0, ("na", 0), .7), (2, ("tin", 0), .45), (3, ("na", 0), .6), (5, ("tin", 0), .45)],
                      "main": [(0, "ge", 1.), (0, ("na", 0), .8), (1, ("tin", 0), .45), (1.5, "te", .35), (2, ("na", 0), .6),
                               (3, "ge", .75), (3, ("na", 0), .6), (4, "ke", .45), (4.5, "te", .35), (5, ("tin", 0), .5)]},
        },
        "4/4": {
            "japan": {"light": [(g, "kane", .85 if g == 0 else .6) for g in (0, 2, 4, 6)] +
                               [(g + 1, "kane_d", .4) for g in (0, 2, 4, 6)],
                      "main": [(k * 0.5, "shime", .95 if k % 8 == 0 else (.62 if k % 2 == 0 else .38)) for k in range(16)]},
            "korea": {"light": [(0, "kkwaeng", .55), (1.5, "kkwaeng_d", .32), (3, "kkwaeng", .45), (4, "kkwaeng_d", .32),
                                (5.5, "kkwaeng_d", .32), (6, "kkwaeng", .45), (7, "kkwaeng_d", .3)],
                      "main": [(0, "kung", 1.), (0, "deok", .7), (1.5, "deok", .55), (3, "kung", .8), (4, "deok", .6),
                               (5.5, "deok", .55), (6, "kung", .7), (7, "deok", .6)]},
            "china": {"light": [(k, ("block", [0, 2, 1, 3, 2, 1, 3, 4][k]), .75 if k % 4 == 0 else .5) for k in range(8)],
                      "main": [(0, "bangu", .8), (1.5, "bangu", .45), (3, "bangu", .6), (4, "bangu", .75),
                               (5.5, "bangu", .45), (7, "bangu", .55), (7.5, "bangu", .4)]},
            "india": {"light": [(0, ("na", 0), .7), (2, ("tin", 0), .5), (4, ("tin", 0), .5), (6, ("na", 0), .6)],
                      "main": [(0, "ge", 1.), (0, ("na", 0), .8), (2, "ge", .6), (2, ("tin", 0), .6), (4, "ge", .7),
                               (4, ("tin", 0), .6), (5, "te", .35), (5.5, "te", .3), (6, "ge", .8), (6, ("na", 0), .7),
                               (7, ("tin", 0), .45)]},
        },
    }
    TUNE = {"na": (60, 67), "tin": (60, 67), "block": (72, 79), "bowl": (55, 62)}   # where each sits

    def tuned_pitch(self, sound, deg=0):
        lo, hi = self.TUNE[sound]
        m = self.sc.pitch(deg)
        while m < lo:
            m += 12
        while m > hi + (5 if sound == "block" else 0):
            m -= 12
        return m

    def asia(self, sec, palette, part, vel, every=1, pan=0.2):
        tr = self.tr
        for i, b in enumerate(range(sec.start, sec.end)):
            if i % every:
                continue
            for pulse, snd, acc in self.ASIA[tr.meter][palette][part]:
                if isinstance(snd, tuple):
                    self.hit(b, pulse + self.j(0.003), snd[0], vel * acc * self.r.uniform(0.9, 1.0), pan,
                             self.tuned_pitch(snd[0], snd[1]))
                else:
                    self.hit(b, pulse + self.j(0.003), snd, vel * acc * self.r.uniform(0.9, 1.0), pan)

    def asia_big(self, sec, palette, vel):
        """The big strokes that punctuate: Japanese clappers, the Korean jing, Chinese opera gongs and
        cymbals, Himalayan singing bowls."""
        for i, b in enumerate(range(sec.start, sec.end)):
            if palette == "japan" and i % 2 == 0:
                self.hit(b, 0, "hyoshigi", vel * 0.8, pan=-0.2)
            elif palette == "korea" and i % 2 == 0:
                self.hit(b, 0, "jing", vel * 0.7)
            elif palette == "china":
                if i % 2 == 0:
                    self.hit(b, 0, "daluo", vel * 0.6, pan=-0.15)
                else:
                    self.hit(b, self.tr.gstart[-1], "xiaoluo", vel * 0.45, pan=0.2)
                if i % 4 == 0:
                    self.hit(b, 0, "bo", vel * 0.4, pan=0.1)
            elif palette == "india" and i % 4 == 0:
                self.hit(b, 0, "bowl", vel * 0.6, pan=0.25, m=self.tuned_pitch("bowl", 0))

    def fills(self, sec, vel, sound="taiko_mid"):
        """A rising roll into every fourth bar."""
        tr = self.tr
        for b in range(sec.start + 3, sec.end, 4):
            n = int(tr.pulses * 2)
            for k in range(n // 2, n):
                self.hit(b, k * 0.5, sound, vel * (0.35 + 0.65 * (k - n // 2) / (n // 2)))


def write_track(rng, style):
    r = rng
    pick = lambda *xs: xs[int(r.integers(len(xs)))]
    S = STYLES[style]
    meter, mode = pick(*S["meters"]), pick(*S["modes"])
    tr = Track(style, meter, r.uniform(*S["p"]), Scale(int(r.integers(*S["tonic"])), MODES[mode]), mode)
    tr.name = f"{pick(*WORDS_A)} {pick(*WORDS_B)}"
    if style == "ritual":
        return write_ritual(tr, r, pick)
    if style == "war":
        return write_war(tr, r, pick)
    w = Lonely(tr, r)
    per = lambda secs: max(4, int(round(secs / tr.bar_len / 4)) * 4)
    plan(tr, [("dusk", per(16), 0.15), ("alone", per(52), 0.45), ("warmth", per(56), 0.75), ("night", per(40), 0.55),
              ("ash", per(18), 0.15)])
    for s in tr.sections:
        s.chords = w.chords(s, still=s.label in ("dusk", "ash"))
    tr.chords = [c for s in tr.sections for c in s.chords]
    q, a = w.lyric_theme()
    q2, a2 = w.lyric_theme()
    solo = {"players": 1}
    if style == "hearth":
        lead, lead_art = pick("tagelharpa", "tagelharpa", "hurdy"), {}
        second, second_art = "cellos", dict(solo, tasto=True)
        ember, roll = pick("lyre", "lyre", "saz"), "lyre"
        pool = ["dombra", "jaw", "horns", "organ", "air", "ghosts", "bowl"]
    elif style == "snowfall":
        lead, lead_art = "cellos", dict(solo, tasto=True)
        second, second_art = pick("willow", "flute", "ocarina"), {}
        ember, roll = "harp", "harp"
        pool = ["air", "violas", "horns", "ghosts", "organ", "trombones", "bowl"]
    else:
        lead, lead_art = "khuur", {}
        second, second_art = pick("cellos", "ney", "ney"), {}
        if second == "cellos":
            second_art = dict(solo, tasto=True)
        ember, roll = pick("lyre", "yatga"), "harp"
        pool = ["jaw", "dombra", "ghosts", "horns", "organ", "air", "bowl"]
    # a few colours from the rest of the orchestra for this track (across tracks, every instrument comes back)
    colours = set(r.choice(pool, size=int(r.integers(3, 5)), replace=False).tolist())
    reed = pick("cbcl", "serpent")
    other_reed = "serpent" if reed == "cbcl" else "cbcl"
    low_brass = "trombones" if "trombones" in colours else pick("tuba", "choir_b", "tuba")
    cycle = lambda x, y: [x, y, w.vary(x), y]
    for s in tr.sections:
        e = s.energy
        w.pedal(s, "octobass", 0.55 + 0.3 * e, tasto=True)
        if lead == "hurdy" and s.label in ("alone", "warmth", "night"):
            w.hurdy(s, 0.0, buzz=0.12 + 0.15 * e)                    # the wheel's buzzing bridge under the tune
        if "bowl" in colours and s.label in ("dusk", "night", "ash"):
            for k, (b, n, deg) in enumerate(w.runs(s)):                # a singing bowl on every other chord
                if k % 2 == 0:
                    m = w.sc.pitch(deg)
                    while m < 55:
                        m += 12
                    while m > 64:
                        m -= 12
                    w.hit(b, 0.5, "bowl", 0.28, pan=w.r.uniform(-0.4, 0.4), m=m)
        if s.label == "dusk":
            w.pedal(s, reed, 0.4, every_s=12)
            w.warm_pads(s, [("choir_b", 40, 52, 2)], 0.25, vowel="m", players=3)
            if "organ" in colours:
                w.warm_pads(s, [("organ", 45, 60, 2)], 0.2)
            w.embers(s, ember, 0.3, density=0.04)
        elif s.label == "alone":
            w.walking_bass(s, "basses", 0.5, tasto=True)
            w.low_counter(s, reed, 0.45)
            w.warm_pads(s, [("cellos", 48, 60, 2)], 0.25, tasto=True, players=3)
            w.rolled(s, roll, 0.3)
            w.melody(s, lead, cycle(q, a), 0.72, extra=lead_art)
            w.embers(s, ember, 0.28, density=0.04)
            if "horns" in colours:
                w.distant_calls(s, "horns", 0.28, cycle(q, a))
        elif s.label == "warmth":
            w.walking_bass(s, "basses", 0.55, tasto=True)
            w.low_counter(s, reed, 0.5)
            w.pedal(s, other_reed, 0.35, every_s=14)
            w.heartbeat_bass(s, "basses", 0.4)
            if low_brass == "tuba":
                w.bassline(s, "tuba", 0.35)
            elif low_brass == "trombones":
                w.warm_pads(s, [("trombones", 40, 55, 2)], 0.22, swell=0.7)
            w.warm_pads(s, [("cellos", 48, 62, 2)], 0.35, tasto=True, players=3)
            if "violas" in colours:
                w.warm_pads(s, [("violas", 55, 67, 2)], 0.28, tasto=True, players=3)
            w.warm_pads(s, [("choir_t", 50, 62, 1), ("choir_b", 43, 55, 1)], 0.32, vowel="o", players=3)
            w.rolled(s, roll, 0.35)
            if "dombra" in colours:
                w.strum_soft(s, "dombra", 0.22)
            phrases = [q, a, w.vary(q), a]
            w.melody(s, lead, phrases[:3], 0.78, extra=lead_art)
            w.melody(s, lead, [a], 0.88, octave=1 if lead != "hurdy" else 0, extra=lead_art, offset=6)  # the climb
            w.melody(s, second, [q, a, w.vary(q)], 0.5, octave=-1 if second == "cellos" else 0, extra=second_art)
            if "air" in colours:
                w.air(s, 0.16)
            w.groove(s, 0.3, "heartbeat", fill=False)
            w.embers(s, ember, 0.3, density=0.06)
        elif s.label == "night":
            w.walking_bass(s, "basses", 0.45, tasto=True)
            w.pedal(s, reed, 0.45)
            w.drone(s, "voice", 0.35, style="kargyraa" if style != "hearth" else "khoomei",
                    vowels=["o", "u", "o"], every_s=9.0)
            w.warm_pads(s, [("choir_b", 40, 52, 2)], 0.3, vowel="m", players=3)
            w.melody(s, second, cycle(q2, a2), 0.62, extra=second_art)
            w.melody(s, lead, [a], 0.55, extra=lead_art, offset=6)
            if "ghosts" in colours:
                w.ghosts(s, 0.18)
            if "jaw" in colours:
                w.jaw(s, 0.3)
            if "horns" in colours:
                w.distant_calls(s, "horns", 0.25, cycle(q2, a2))
            if "air" in colours:
                w.air(s, 0.12)
            w.embers(s, ember, 0.25, density=0.04)
        else:  # ash
            w.pedal(s, reed, 0.3, every_s=12)
            w.warm_pads(s, [("choir_b", 40, 52, 2)], 0.22, vowel="m", players=3)
            if "organ" in colours:
                w.warm_pads(s, [("organ", 45, 60, 2)], 0.18)
            w.melody(s, lead if lead != "hurdy" else "willow", [a], 0.5, extra=lead_art)
    tr.events.sort(key=lambda e: e.t)
    tr.lead = lead
    tr.second, tr.ember = second, ember
    tr.colours = sorted(colours)
    odds = WEATHER_ODDS[style]
    tr.weather = list(odds)[int(r.choice(len(odds), p=list(odds.values())))]   # drawn last: notes unchanged
    return tr


FORCE_PALETTE = None      # tools: '' for none, or 'japan' | 'korea' | 'china' | 'india'


def write_ritual(tr, r, pick):
    """A drum circle: gathering → circle → trance → storm → embers."""
    w = Ritual(tr, r)
    per = lambda secs: max(4, int(round(secs / tr.bar_len / 4)) * 4)
    plan(tr, [("gathering", per(18), 0.2), ("circle", per(40), 0.5), ("trance", per(44), 0.75),
              ("storm", per(40), 1.0), ("embers", per(18), 0.2)])
    for s in tr.sections:
        s.chords = [0] * s.bars                                    # one drone, the drums carry the music
    tr.chords = [c for s in tr.sections for c in s.chords]
    chant = pick("kargyraa", "khoomei")
    palette = [None, "japan", "korea", "china", "india"][int(r.choice(5, p=[0.12, 0.22, 0.22, 0.22, 0.22]))]
    if FORCE_PALETTE is not None:                                  # tools/previews only (the draw above still happens)
        palette = FORCE_PALETTE or None
    hands = r.random() < 0.6                                       # a darbuka in the circle, or hoof rattles
    horn_q, horn_a = w.lyric_theme()
    for s in tr.sections:
        e = s.energy
        w.pedal(s, "octobass", 0.32 + 0.18 * e, tasto=True)
        if palette:                                                  # the Asian layers, building with the circle
            if s.label == "gathering":
                w.asia_big(s, palette, 0.45)
            elif s.label == "circle":
                w.asia(s, palette, "light", 0.4)
            elif s.label == "trance":
                w.asia(s, palette, "light", 0.45)
                w.asia(s, palette, "main", 0.55, pan=-0.15)
            elif s.label == "storm":
                w.asia(s, palette, "light", 0.5)
                w.asia(s, palette, "main", 0.65, pan=-0.15)
                w.asia_big(s, palette, 0.7)
            else:
                w.asia(s, palette, "light", 0.3, every=2)
                w.asia_big(s, palette, 0.4)
        if s.label == "gathering":
            w.drums_layer(s, "heart", 0.55, crescendo=True)
            w.drums_layer(s, "rattle", 0.25, every=2, pan=0.3)
            w.pedal(s, "serpent", 0.3, every_s=12)
        elif s.label == "circle":
            w.drums_layer(s, "circle", 0.6)
            w.drums_layer(s, "heart", 0.4)
            if hands:
                w.drums_layer(s, "hands", 0.45, pan=0.25)
            w.drums_layer(s, "rattle", 0.3, pan=0.3)
            w.fills(s, 0.45, "frame")
            w.drone(s, "voice", 0.35, style=chant, vowels=["o", "a", "o"], every_s=8.0)
        elif s.label == "trance":
            w.drums_layer(s, "circle", 0.7)
            w.drums_layer(s, "shaman", 0.75)
            w.drums_layer(s, "rattle", 0.35, pan=0.3)
            w.drums_layer(s, "sticks", 0.4, pan=-0.35)
            w.drums_layer(s, "hands" if hands else "hooves", 0.45, pan=0.25)
            w.fills(s, 0.55)
            w.jaw(s, 0.4)
            w.drone(s, "voice", 0.4, style=chant, vowels=["o", "a", "e", "o"], every_s=7.0)
            w.pedal(s, "cbcl", 0.35, every_s=12)
        elif s.label == "storm":
            w.drums_layer(s, "taiko", 0.9, crescendo=True)
            w.drums_layer(s, "circle", 0.75)
            w.drums_layer(s, "shaman", 0.8)
            w.drums_layer(s, "rattle", 0.4, pan=0.3)
            w.drums_layer(s, "sticks", 0.45, pan=-0.35)
            w.fills(s, 0.7, "taiko_mid")
            w.tamtam(s.start, 0.5)
            w.drone(s, "voice", 0.45, style="kargyraa", vowels=["o", "a", "o"], every_s=7.0)
            w.warm_pads(s, [("choir_t", 48, 60, 1), ("choir_b", 40, 52, 1)], 0.35, vowel="o", players=3)
            w.distant_calls(s, "horns", 0.32, [horn_q, horn_a, horn_q, horn_a])
            w.drums_layer(s, "rims", 0.4, pan=0.2)
            for b in range(s.start, s.end, 4):                     # a soft metal strike every fourth bar
                w.hit(b, 0, "anvil", 0.18, pan=-0.4)
            w.pedal(s, "serpent", 0.4, every_s=10)
        else:  # embers
            w.drums_layer(s, "heart", 0.5)
            w.drums_layer(s, "rattle", 0.2, every=2, pan=0.3)
            w.bell(s.start, 0.25)
    tr.events.sort(key=lambda e: e.t)
    tr.lead, tr.second, tr.ember = "voice", "jaw", None
    tr.colours = ["horns", "jaw"] + ([palette] if palette else [])
    tr.palette = palette
    odds = WEATHER_ODDS["ritual"]
    tr.weather = list(odds)[int(r.choice(len(odds), p=list(odds.values())))]
    return tr


# ════════════════════════════════════════════════════════════════════════════
#  war (^w): no sections — one escalation from the first bar to the last
# ════════════════════════════════════════════════════════════════════════════

WAR_A = ["crimson", "iron", "burning", "broken", "red", "black", "shattered", "howling", "blood", "fallen",
         "screaming", "last", "thousand", "trampled", "scorched"]
WAR_B = ["charge", "siege", "wall", "banner", "tide", "rampart", "horde", "onslaught", "breach", "fury", "host",
         "gate", "hooves", "arrows", "fire"]
WAR_PROGS = [[0, 1, 0, 10], [0, 0, 1, 0], [0, 8, 1, 0], [0, 3, 1, 0], [0, 10, 8, 1], [0, 1, 3, 1]]
WAR_CHAOS_ROOTS = [6, 11, 1, 4, 2, 9, 5]
WAR_IRREGULAR = [[2, 2, 3], [2, 3], [2, 2, 2, 3], [3, 3, 2], [3, 2, 2], [2, 2, 2, 2, 3], [3, 3]]
# a beat of the lead riff: (pulse, length in pulses); the pulse is an eighth note
WAR_CELLS = [[(0, 1), (1, 1)], [(0, .5), (.5, .5), (1, 1)], [(0, 1), (1, .5), (1.5, .5)],
             [(0, .5), (.5, .5), (1, .5), (1.5, .5)], [(0, 1.5), (1.5, .5)], [(0, 2)]]
WAR_CELL_P = [0.22, 0.22, 0.2, 0.2, 0.1, 0.06]
WAR_LEADS = ["khuur", "tagelharpa", "violins", "cellos", "khuur", "tagelharpa", "violins", "hurdy"]   # bowed only
WAR_CHAOS_HITS = ["anvil", "stick", "tek", "hyoshigi", "kane_d", "kkwaeng_d", "bangu", "te", "ke", "rattle",
                  "frame_rim", "taiko_rim", "deok", "block"]


def _span(tr, b, L):
    return sum(tr.ps[k] * sum(tr.bar_groups[k]) for k in range(b, b + L))


class War(Ritual):
    """Battle music. Everything is a function of x, how far into the track we are (0 → 1): tempo, loudness,
    which layers play, how dense and how dissonant they are, and how often the music breaks — odd bars
    (7/8, 5/8, 11/8 …), a beat torn out of the bar before a crash, chromatic chords, clusters, falls,
    riffs in canon and a tritone apart. Layers enter one by one at their own random points."""

    def __init__(self, tr, rng, enter):
        super().__init__(tr, rng)
        self.enter = enter

    # ── per-bar facts ──────────────────────────────────────────────────────
    def x(self, b):
        return self.tr.bar_x[b]

    def ramp(self, b, name, over=0.12):
        """0 before the layer enters; from a quarter up to full over the next `over` of the track."""
        e = self.enter[name]
        return float(np.clip((self.x(b) - e) / over + 0.25, 0, 1)) if self.x(b) >= e else 0.0

    def V(self, b):
        return 0.58 + 0.42 * self.x(b)

    def beats(self, b):
        """(pulse, group length) for each beat of bar b."""
        return list(zip(self.tr.gst[b], self.tr.bar_groups[b]))

    def root(self, b):
        return self.tr.tonic + self.tr.roots[b]

    def at(self, inst, m, center=None):
        return _fit(inst, m, center)

    def add(self, b, pulse, inst, m, dur, vel, sd=0.003, **art):
        self.tr.add(self.tr.t(b, pulse) + self.j(sd), inst, m, dur, vel, **art)

    def hit(self, b, pulse, sound, v, pan=0.0, m=0.0):
        self.tr.add(self.tr.t(b, pulse) + self.j(0.002), "drum", m, 1.0, v, sound=sound, pan=pan)

    def hit_t(self, t, sound, v, pan=0.0, m=0.0):
        self.tr.add(t, "drum", m, 1.0, v, sound=sound, pan=pan)

    def timp_pitch(self, m):
        while m > 50:
            m -= 12
        while m < 38:
            m += 12
        return m

    # ── the engine room: low strings, drums, horses, the heart ────────────
    def low(self, b, run_start, run_len):
        """Double basses bowing the root under everything (they were an octobass until 2026-11-25); the
        contrabass reeds join early, the serpent barking on the beats."""
        tr, x = self.tr, self.x(b)
        if b == run_start:
            dur = _span(tr, b, run_len) + 0.05
            self.add(b, 0, "basses", self.at("basses", self.root(b), 33), dur, 0.55 + 0.3 * x, attack=0.06,
                     swell=0.2, players=3)
            if self.ramp(b, "reeds"):
                self.add(b, 0, "cbcl", self.at("cbcl", self.root(b), 38), dur,
                         0.5 * self.ramp(b, "reeds") + 0.2 * x, attack=0.05)
        if self.ramp(b, "reeds"):
            for g, n in self.beats(b):
                if g == 0 or self.r.random() < 0.3 + 0.5 * x:
                    m = self.at("serpent", self.root(b) + (7 if g and self.r.random() < 0.3 else 0), 40)
                    self.add(b, g, "serpent", m, tr.ps[b] * n * 0.7, (0.45 + 0.4 * x) * self.ramp(b, "reeds"),
                             rr=True)

    def gallop(self, b):
        """Cellos and basses in spiccato: da-dada on every beat, the cavalry under the music."""
        x, V = self.x(b), self.V(b)
        for g, n in self.beats(b):
            hits = [(0, 1.0), (1, 0.62), (1.5, 0.7)] if n == 2 else [(0, 1.0), (1, 0.6), (2, 0.65), (2.5, 0.7)]
            for p, acc in hits:
                for inst, iv, c, v in (("basses", 0, 36, 0.9), ("cellos", 0, 48, 0.8), ("cellos", 7, 52, 0.55 * x)):
                    if v > 0.05:
                        self.add(b, g + p, inst, self.at(inst, self.root(b) + iv, c), self.tr.ps[b] * 0.5,
                                 V * acc * v, sd=0.002, art="spic")

    def drums(self, b):
        tr, x, V = self.tr, self.x(b), self.V(b)
        beats = self.beats(b)
        for k, (g, n) in enumerate(beats):
            self.hit(b, g, "wtaiko", V * (1.0 if k == 0 else 0.8), pan=self.r.normal(0, 0.1))
            if k % 2 == 1:
                self.hit(b, g, "shaman", V * 0.75, pan=-0.2)
                self.hit(b, g, "taiko_rim", V * 0.5 * (0.4 + x), pan=0.25)
            if x > 0.15:                                       # the taiko answer the gallop
                self.hit(b, g + n - 0.5, "taiko_mid", V * (0.35 + 0.4 * x))
            if x > 0.55:
                self.hit(b, g + 1, "wtaiko", V * 0.65 * x)
            if x > 0.4 and self.r.random() < x:
                self.hit(b, g + 0.5, "frame", V * 0.4, pan=0.3)
        if self.ramp(b, "snare"):                               # sticks and rattles: a 16th drive that fills in
            dens, v = 0.25 + 0.6 * x, V * 0.28 * self.ramp(b, "snare")
            P = sum(tr.bar_groups[b])
            for i in range(int(P * 2)):
                p = i * 0.5
                acc = 1.0 if p in tr.gst[b] else 0.55
                if acc == 1.0 or self.r.random() < dens:
                    self.hit(b, p, "stick" if i % 2 == 0 else "rattle", v * acc, pan=-0.35 if i % 2 == 0 else 0.35)
            if x > 0.3:
                for i in range(int(P)):
                    if self.r.random() < 0.3 * x:
                        self.hit(b, i + 0.5, "frame_rim", v * 0.6, pan=0.15)
        if self.ramp(b, "hands"):                               # darbuka on the off-beats
            for g, n in beats:
                self.hit(b, g, "doum", V * 0.45, pan=0.2)
                self.hit(b, g + 1, "tek", V * 0.4, pan=0.3)
                if self.r.random() < x:
                    self.hit(b, g + 1.5, "tek", V * 0.3, pan=0.3)

    def poly(self, b):
        """Dotted-eighth strokes (three against two) that drift against everything else."""
        P = sum(self.tr.bar_groups[b])
        p = 0.0
        while p < P:
            self.hit(b, p, "kung", self.V(b) * 0.6 * self.ramp(b, "poly"), pan=-0.4)
            self.hit(b, p, "ge", self.V(b) * 0.5 * self.ramp(b, "poly"), pan=0.4)
            p += 1.5

    def hooves(self, b):
        """Riders: each horse four footfalls a few hundredths of a second apart on every beat; more horses as
        the battle grows, each on its own side and a little out of step."""
        tr, x = self.tr, self.x(b)
        for h in range(1 + int(3 * x)):
            pan, lag = self.rider[h]
            for g, n in self.beats(b):
                t0 = tr.t(b, g) + lag * tr.ps[b] + self.j(0.004)
                for k, a in enumerate((0.5, 0.35, 0.6, 0.9)):
                    self.hit_t(t0 + k * 0.045, "hoof", (0.12 + 0.15 * x) * a * self.r.uniform(0.8, 1.0), pan=pan)

    def heart(self, b):
        """The warrior's heart, beating at the tempo: lub-dub on every beat, louder as the battle goes on."""
        x = self.x(b)
        for g, n in self.beats(b):
            t0 = self.tr.t(b, g)
            self.hit_t(t0, "frame", 0.18 + 0.27 * x)                       # under the war drums, not over them
            self.hit_t(t0 + 0.11, "frame", (0.18 + 0.27 * x) * 0.55)
            if x > 0.5:
                self.hit_t(t0, "kung", 0.6 * x)


    # ── the string section and the war drums (feedback 2026-11-25: more strings and percussion, fewer keys) ──
    def string_drive(self, b):
        """Violins in spiccato sixteenths over the gallop (root, fifth, octave), the violas a fifth under them."""
        tr, x = self.tr, self.x(b)
        v = self.V(b) * 0.55 * self.ramp(b, "sdrive")
        for g, n in self.beats(b):
            pat = (0, 12, 7, 12, 0, 12) if n == 3 else (0, 12, 7, 12)
            for i, iv in enumerate(pat):
                acc = 1.0 if i == 0 else 0.62
                self.add(b, g + i * 0.5, "violins", self.at("violins", self.root(b) + iv, 74), tr.ps[b] * 0.45,
                         v * acc, sd=0.002, art="spic", players=4)
                if x > 0.2 and i % 2 == 0:
                    self.add(b, g + i * 0.5, "violas", self.at("violas", self.root(b) + iv - 5, 62), tr.ps[b] * 0.45,
                             v * acc * 0.8, sd=0.002, art="spic", players=3)

    def string_runs(self, b):
        """A sixteenth-note scale tearing up through the strings into the next downbeat."""
        tr, sc, x, r = self.tr, self.sc, self.x(b), self.r
        if r.random() > 0.25 + 0.6 * x:
            return
        g, n = self.beats(b)[-1]
        steps = int(2 * n)
        if x > 0.5:                                                      # a whole bar's last two beats when wild
            g, steps = (self.beats(b)[-2][0], steps + 2 * self.beats(b)[-2][1]) if len(self.beats(b)) > 1 else (g, steps)
        v = self.V(b) * 0.6 * self.ramp(b, "runs")
        d0 = sc.near(self.root(b) + 12 * round((62 - self.root(b)) / 12))
        for k in range(steps):
            m = sc.pitch(d0 + k) + 0.0
            q = k / max(1, steps - 1)
            for inst, o in (("violins", 12), ("violas", 0)):
                mm = self.at(inst, m + o, m + o)
                self.add(b, g + k * 0.5, inst, mm, tr.ps[b] * 0.45, v * (0.55 + 0.45 * q), sd=0.002, art="spic",
                         players=3)

    def war_drums(self, b):
        """The big drums: davul marching under everything (DUM . tek tek), the beopgo booming on the strong
        beats and rolling into the bar line, the odaiko under the downbeats."""
        tr, x, r = self.tr, self.x(b), self.r
        V = self.V(b)
        beats = self.beats(b)
        for k, (g, n) in enumerate(beats):
            self.hit(b, g, "davul", V * (0.95 if k == 0 else 0.75), pan=-0.15)
            self.hit(b, g + 1, "davul_tek", V * 0.5, pan=0.3)
            if n == 3 or r.random() < 0.3 + 0.6 * x:
                self.hit(b, g + n - 0.5, "davul_tek", V * 0.4, pan=0.3)
            if x > 0.45 and r.random() < x - 0.3:
                self.hit(b, g + 1.5, "davul", V * 0.55, pan=-0.15)
        bg = self.ramp(b, "beopgo")
        if bg:
            for k, (g, n) in enumerate(beats):
                if k % 2 == 0 or x > 0.35:
                    self.hit(b, g, "beopgo", V * bg * (1.0 if k == 0 else 0.8), pan=0.2)
            if b % 4 == 3 or r.random() < 0.15 + 0.5 * x:               # a roll into the next bar
                g, n = beats[-1]
                steps = int(4 * n)
                for i in range(steps):
                    self.hit(b, g + i * 0.25, "beopgo", V * bg * (0.3 + 0.6 * i / steps), pan=0.2 - 0.4 * (i % 2))
        od = self.ramp(b, "odaiko")
        if od and (b % 2 == 0 or x > 0.3):
            self.hit(b, 0, "odaiko", V * od)
            if x > 0.6 and len(beats) > 2:
                self.hit(b, beats[len(beats) // 2][0], "odaiko", V * od * 0.8)

    # ── brass ──────────────────────────────────────────────────────────────
    def stabs(self, b):
        """Trombones and tuba: power chords on the accents; with x they move off the beat, go out of tune
        and fall."""
        tr, x, r = self.tr, self.x(b), self.r
        v = self.V(b) * (0.4 + 0.6 * self.ramp(b, "brass"))
        tones = tr.tones[b]
        P = sum(tr.bar_groups[b])
        spots = [g for g, _ in self.beats(b) if g == 0 or r.random() < 0.35 + 0.5 * x]
        spots += [k * 0.5 for k in range(int(2 * P)) if k % 2 and r.random() < 0.12 * x]
        spots = sorted(set(spots))
        for p in spots:
            dur = tr.ps[b] * (0.9 if p else 1.6)
            art = {"attack": 0.02}
            if x > self.enter["falls"] and p == spots[-1] and r.random() < 0.5:
                art["bend"] = [(0, 0), (dur * 0.5, 0), (dur * 1.5, -r.uniform(300, 1200))]
                dur *= 1.5
            if "bend" not in art:
                art["rr"] = True
            for iv in [0, 7] + [i for i in tones if i not in (0, 7, 12)][:1]:
                m = self.at("trombones", self.root(b) + iv, 50)
                if r.random() < x:
                    m += 0.15 * int(r.choice([-1, 1]))                       # tuning goes to pieces
                self.add(b, p, "trombones", m, dur, v * 0.9, sd=0.004, players=2, **art)
            self.add(b, p, "tuba", self.at("tuba", self.root(b), 33), dur, v, sd=0.003, attack=0.02, rr=True)
            for inst, iv, cc in (("violins", 12, 76), ("violas", 7, 62), ("cellos", 0, 50)):    # the strings dig in
                self.add(b, p, inst, self.at(inst, self.root(b) + iv, cc), tr.ps[b] * 0.5, v * 0.9, sd=0.003,
                         art="spic", players=3)

    def calls(self, b):
        """Horn calls across the field: short-short-long up the chord, answered from elsewhere, overlapping."""
        tr, x, r = self.tr, self.x(b), self.r
        if b % 2 or r.random() > 0.35 + 0.6 * x:
            return
        v = self.V(b) * 0.8 * self.ramp(b, "horns")
        for _ in range(1 + int(2.5 * x * r.random())):
            shape = [[0, 7, 12], [7, 12, 7, 12], [0, 0, 7], [12, 7, 0], [0, 5, 7, 12]][int(r.integers(5))]
            p = float(r.choice([0, 1, 2, 4]))
            pan = float(r.uniform(-0.8, 0.8))
            for k, iv in enumerate(shape):
                last = k == len(shape) - 1
                ln = 2.5 if last else 0.5
                m = self.at("horns", self.root(b) + iv, 60) + (0.15 * int(r.choice([-1, 0, 1])) if x > 0.6 else 0)
                art = {"attack": 0.02, "pan": pan, "players": 3}
                if last and r.random() < 0.3 + 0.5 * x:                   # a rip up into it
                    art.update({"from": m - 7, "glide": 0.08})
                if last and x > self.enter["falls"] and r.random() < 0.4:
                    art["bend"] = [(0, 0), (ln * tr.ps[b] * 0.6, 0), (ln * tr.ps[b] * 1.4, -r.uniform(200, 700))]
                if "from" not in art and "bend" not in art:
                    art["rr"] = True
                self.add(b, p, "horns", m, ln * tr.ps[b] * 0.95, v, sd=0.004, **art)
                p += ln

    # ── the riff ───────────────────────────────────────────────────────────
    def riff(self):
        """Eight beats of a fast riff in the mode: cells of eighths and sixteenths, a restless line that keeps
        coming back to the tonic and the half step above it."""
        r = self.r
        out, d = [], int(r.choice([0, 0, 4]))
        for k in range(8):
            cell = WAR_CELLS[int(r.choice(len(WAR_CELLS), p=WAR_CELL_P))]
            notes = []
            for i, (p, ln) in enumerate(cell):
                if k % 4 == 0 and i == 0:
                    d = int(r.choice([0, 0, 1, 4]))
                notes.append((p, ln, d))
                d = int(np.clip(d + int(r.choice([-1, 1, -1, 1, 2, -2, 0, 3])), -2, 8))
            out.append(notes)
        return out

    def lead(self, b, riffs, inst, pos, voice="lead"):
        """Lay the riff over bar b from riff beat `pos`; returns the next position. Beats of three pulses add
        one more note, so odd bars push the riff across the bar line."""
        tr, sc, x, r = self.tr, self.sc, self.x(b), self.r
        c = ORCHESTRA[inst]
        mid = (c.low + c.high) / 2 + (3 if inst in ("flute", "ney") else -2)
        base = 12 * round((mid - (tr.tonic + 4)) / 12)
        rt = ((tr.roots[b] + 6) % 12) - 6
        shift = {"lead": 0, "canon": 0, "tritone": 6}[voice]
        v = self.V(b) * {"lead": 0.85, "canon": 0.55, "tritone": 0.5}[voice] * (0.5 + 0.5 * self.ramp(b, "lead"))
        k = pos
        for g, n in self.beats(b):
            riff = riffs[(k // 16) % len(riffs)]
            cell = list(riff[k % 8])
            if n == 3:
                cell.append((2, 1, cell[-1][2]))
            for p, ln, d in cell:
                if r.random() < 0.3 * x:                                    # the riff frays
                    d += int(r.choice([-1, 1]))
                m = sc.pitch(d) + rt + base + shift
                if x > 0.6 and r.random() < 0.15 * x:
                    m += float(r.choice([-1, 1]))                             # out of the mode altogether
                while m > c.high:
                    m -= 12
                while m < c.low:
                    m += 12
                dur = ln * tr.ps[b] * 0.92
                if voice != "lead":
                    art = {"art": "spic", "players": 2}
                else:
                    art = {"rr": True} if inst == "saz" else {"attack": 0.02, "rr": True}
                    if inst == "violins":
                        art["players"] = 2
                pulse = g + p + (2 if voice == "canon" else 0)
                art["bus"] = "lead" if voice == "lead" else "riff2"          # its own bus (mix measurements)
                self.add(b, pulse, inst, m, dur, v * (1.0 if p == 0 else 0.85), sd=0.004, **art)
                if voice == "lead" and x > self.enter["unison"]:            # the whole section on the riff
                    for di, do in (("violins", 12), ("cellos", -12)):
                        if di != inst:
                            self.add(b, pulse, di, self.at(di, m + do, m + do), dur, v * 0.6, sd=0.004,
                                     attack=0.02, players=2, rr=True, bus="lead")
                if voice == "lead" and x > self.enter["choir_riff"] and ln >= 1:     # the choir takes up the riff
                    self.add(b, pulse, "choir_t", self.at("choir_t", m, 60), dur, v * 0.7, sd=0.006, vowel="a",
                             players=3, attack=0.03, rr=True)
                if voice == "lead" and x > self.enter["double"] and ln >= 1:
                    self.add(b, pulse, "horns", self.at("horns", m - 12, 58), dur, v * 0.6, sd=0.005, attack=0.03,
                             players=2, rr=True, bus="lead")
            k += 1
        return k

    # ── strings above, voices, colours ─────────────────────────────────────
    def violins_climb(self, b, run_start, run_len):
        """High tremolo that climbs a semitone at a time over the whole track: the tension never resolves."""
        tr, x = self.tr, self.x(b)
        if b != run_start:
            return
        dur = _span(tr, b, run_len) + 0.1
        m = 74 + int(round(16 * x))
        v = self.V(b) * 0.55 * self.ramp(b, "violins")
        self.add(b, 0, "violins", m, dur, v, art="trem", players=2, attack=0.05)
        if x > 0.6:
            self.add(b, 0, "violins", m + 1, dur, v * 0.7, art="trem", players=2, attack=0.05)   # a rub
        if x > self.enter["falls"] and self.r.random() < 0.25:
            self.add(b, 0, "violins", min(m + 12, 98), dur, v * 0.6, art="trem", players=2,
                     bend=[(0, 0), (dur * 0.5, 0), (dur, -1200)])               # a shriek that falls away

    def violas(self, b):
        tr = self.tr
        v = self.V(b) * 0.5 * self.ramp(b, "violas")
        for g, n in self.beats(b):
            for i, iv in enumerate((0, 7, 12, 7, 0, 7)[: n * 2]):
                self.add(b, g + i * 0.5, "violas", self.at("violas", self.root(b) + iv, 60), tr.ps[b] * 0.45,
                         v * (1.0 if i == 0 else 0.65), sd=0.002, art="spic")

    def chant(self, b):
        """Men shouting on the beats, 'HA', more beats as it goes on."""
        x, r = self.x(b), self.r
        v = self.V(b) * 0.9 * self.ramp(b, "chant")
        for k, (g, n) in enumerate(self.beats(b)):
            if k % 2 == 0 or x > 0.35 or r.random() < x:
                vw = str(r.choice(["a", "a", "o", "e"]))
                for inst, iv, c in (("choir_b", 0, 48), ("choir_t", 7, 57)):
                    self.add(b, g, inst, self.at(inst, self.root(b) + iv, c), 0.16, v, sd=0.006,
                             vowel=vw, players=3, attack=0.015, rr=True)

    def screams(self, b, run_start, run_len):
        """Sopranos and altos high on a cluster, falling at the end of each chord."""
        tr, r = self.tr, self.r
        if b != run_start:
            return
        dur = _span(tr, b, run_len)
        v = self.V(b) * 0.5 * self.ramp(b, "screams")
        bend = [(0, 0), (dur * 0.7, 0), (dur, -r.uniform(300, 900))]
        for inst, iv in (("choir_s", 12), ("choir_s", 13), ("choir_a", 6)):
            self.add(b, 0, inst, self.at(inst, self.root(b) + iv, 74 if inst == "choir_s" else 66), dur, v,
                     sd=0.02, vowel="a", players=2, attack=0.08, bend=bend)

    def throat(self, b, run_start, run_len):
        if b != run_start:
            return
        self.add(b, 0, "voice", self.at("voice", self.root(b), 40), _span(self.tr, b, run_len),
                 (0.55 + 0.35 * self.x(b)) * self.ramp(b, "throat"), style="kargyraa", vowels=["o", "a", "o"])

    # ── voices (feedback 2026-11-25: more throat singing and chorus) ───────────
    def grunts(self, b):
        """The throat singer barking kargyraa on the strong beats, then on every beat."""
        x, r = self.x(b), self.r
        v = (0.45 + 0.35 * x) * self.ramp(b, "grunts")
        for k, (g, n) in enumerate(self.beats(b)):
            if k % 2 == 0 or x > 0.5:
                self.add(b, g, "voice", self.at("voice", self.root(b), 40), self.tr.ps[b] * n * 0.6, v,
                         sd=0.005, style="kargyraa", vowels=[str(r.choice(["o", "a"]))], rr=True)

    def sygyt(self, b, run_start, run_len):
        """A whistling overtone line (sygyt) over the chord: the harmonics step on the beats."""
        tr, r = self.tr, self.r
        if b != run_start:
            return
        dur = _span(tr, b, run_len)
        hs = [6, 8, 9, 10, 12] if 3 not in tr.tones[b] else [6, 7, 8, 10, 12]
        st, t, k = [(0.0, 8)], 0.0, 0
        for bb in range(b, b + run_len):
            for g, n in self.beats(bb):
                st.append((tr.t(bb, g) - tr.t(b, 0), hs[int(r.integers(len(hs)))]))
        self.add(b, 0, "voice", self.at("voice", self.root(b), 43), dur, 0.55 * self.ramp(b, "sygyt") + 0.15,
                 style="sygyt", harmonics=st, vowels=["ö", "u"])

    def war_choir(self, b, run_start, run_len):
        """A men's choir holding the chord (open fifths, 'o' opening to 'a'); later the women above them."""
        tr, x = self.tr, self.x(b)
        if b != run_start:
            return
        dur = _span(tr, b, run_len) + 0.05
        v = (0.42 + 0.33 * x) * self.ramp(b, "mchoir")
        for inst, iv, c in (("choir_b", 0, 45), ("choir_b", 7, 50), ("choir_t", 12, 57), ("choir_t", 7, 55)):
            self.add(b, 0, inst, self.at(inst, self.root(b) + iv, c), dur, v, sd=0.02, vowels=["o", "a"],
                     players=4, attack=0.1, swell=0.3)
        w = self.ramp(b, "women")
        if w:
            for inst, iv, c in (("choir_a", 12, 66), ("choir_s", 19, 74)):
                self.add(b, 0, inst, self.at(inst, self.root(b) + iv, c), dur, (0.3 + 0.3 * x) * w, sd=0.02,
                         vowels=["a"], players=3, attack=0.12, swell=0.3)

    def jaw_riff(self, b):
        tr, r = self.tr, self.r
        hits = [(g + k * 0.5) for g, n in self.beats(b) for k in range(2 * n) if k == 0 or r.random() < 0.5]
        hs = [6, 8, 9, 10, 12]
        p = tr.ps[b]
        tr.add(tr.t(b, 0), "jaw", self.at("jaw", self.root(b), 46), p * sum(tr.bar_groups[b]),
               0.45 * self.ramp(b, "jaw"),
               plucks=[(p * h, 1.0 if h in tr.gst[b] else 0.7) for h in hits],
               mouth=[(p * h, hs[int(r.integers(len(hs)))]) for h in hits])

    def buzz(self, b):
        """The hurdy-gurdy's buzzing bridge rattling on every eighth, its drones under it."""
        tr = self.tr
        p = tr.ps[b]
        L = p * sum(tr.bar_groups[b])
        strokes = [(p * k, 1.0 if k in tr.gst[b] else 0.6) for k in range(sum(tr.bar_groups[b]))]
        tr.add(tr.t(b, 0), "buzz", self.at("buzz", self.root(b), 50), L, 0.14 * self.ramp(b, "buzz"), strokes=strokes)
        if b % 4 == 0:
            self.add(b, 0, "hurdy", self.at("hurdy", self.tr.tonic, 50), L * 4, 0.35, part="drone")

    def strum(self, b):
        """Dombra in eighths, saz in sixteenths once it gets wild: the power fifth, tremolo picked."""
        tr, x = self.tr, self.x(b)
        v = self.V(b) * 0.18 * self.ramp(b, "strum")
        P = sum(tr.bar_groups[b])
        for inst, step, c in (("dombra", 2.0, 52), ("saz", 1.0, 62)):
            lo = self.at(inst, self.root(b), c)
            p = 0.0
            while p < P - 1e-6:
                acc = 1.0 if p in tr.gst[b] else 0.6
                for s, m in enumerate((lo, lo + 7.0)):
                    self.add(b, p + s * 0.02, inst, m, tr.ps[b] * step * 1.2, v * acc, sd=0.002, bright=1.1,
                             rr=True)
                p += step

    def sweeps(self, b):
        """Harp and lyre glissandi into each chord, a yatga bending under them."""
        tr, r = self.tr, self.r
        v = self.V(b) * 0.22 * self.ramp(b, "harps")
        t0 = tr.t(b, 0)
        tones = [self.root(b) + iv for iv in (0, 7, 12, 15, 19, 24, 27, 31)]
        seq = tones if r.random() < 0.6 else tones[::-1]
        for k, m in enumerate(seq):
            tr.add(max(0.0, t0 - (len(seq) - k) * 0.03), "harp", self.at("harp", m, 60 + 2 * (k - 4)), 1.2,
                   v * (0.6 + 0.05 * k), rr=True)
        for k, m in enumerate(seq[:5]):
            tr.add(t0 + k * 0.03, "lyre", self.at("lyre", m, 64), 0.8, v * 0.8, rr=True)
        tr.add(t0, "yatga", self.at("yatga", self.root(b) + 7, 70), 1.5, v,
               bend=[(0, -200), (0.15, 0), (1.0, 0), (1.5, -150)])

    def shrieks(self, b):
        """Flutes and ocarina screaming high: trills, and calls that fall like arrows; the ney wails."""
        tr, x, r = self.tr, self.x(b), self.r
        v = self.V(b) * 0.38 * self.ramp(b, "winds")
        for _ in range(int(r.poisson(0.6 + 2.0 * x))):
            inst = str(r.choice(["flute", "willow", "ocarina", "ney"]))
            c = ORCHESTRA[inst]
            m = self.at(inst, self.root(b) + float(r.choice([7, 12, 13, 6])), c.high - 5)
            p = float(r.integers(0, sum(tr.bar_groups[b])))
            dur = tr.ps[b] * float(r.choice([2, 3, 4]))
            art = {"pan": float(r.uniform(-0.8, 0.8)), "attack": 0.02}
            if r.random() < 0.5:
                art["trill"] = (1.0, float(r.uniform(9, 13)), 0.0)
            else:
                art["bend"] = [(0, 0), (dur * 0.3, 0), (dur, -float(r.uniform(500, 1400)))]   # an arrow falling
            if inst == "ney":
                art["scoop"] = 120
            self.add(b, p, inst, m, dur, v, sd=0.01, **art)

    def organ(self, b, run_start, run_len):
        tr, x = self.tr, self.x(b)
        if b != run_start:
            return
        dur = _span(tr, b, run_len)
        for iv in ([0, 1, 6] if x > 0.85 else [0, 1, 7]):
            self.add(b, 0, "organ", self.at("organ", self.root(b) + iv, 50), dur, 0.4 * self.ramp(b, "organ"), sd=0.01,
                     players=1)

    # ── metal, timpani and the battlefield ─────────────────────────────────
    def metal(self, b, change):
        tr, x, r = self.tr, self.x(b), self.r
        V = self.V(b)
        a = self.ramp(b, "asia")
        if a:
            for i in range(int(2 * sum(tr.bar_groups[b]))):                 # shime drive under it all
                if r.random() < 0.4 + 0.6 * x:
                    self.hit(b, i * 0.5, "shime", V * a * (0.3 if i % 2 else 0.45), pan=-0.3)
            for g, n in self.beats(b):
                if r.random() < 0.5:
                    self.hit(b, g + 1, "kkwaeng" if r.random() < 0.3 else "kkwaeng_d", V * a * 0.2, pan=0.45)
                if r.random() < 0.3:
                    self.hit(b, g, "kane" if r.random() < 0.3 else "kane_d", V * a * 0.2, pan=-0.45)
                if r.random() < 0.4 * x:
                    self.hit(b, g + 0.5, "bangu", V * a * 0.45, pan=0.1)
                if r.random() < 0.08:
                    rt = ((tr.roots[b] + 6) % 12) - 6
                    self.hit(b, g, "na" if r.random() < 0.5 else "tin", V * a * 0.45, pan=0.3,
                             m=self.tuned_pitch("na", 0) + rt)
                if r.random() < 0.3:
                    self.hit(b, g + 1.5, "deok", V * a * 0.4, pan=-0.1)
            if b % 4 == 0:
                self.hit(b, 0, "hyoshigi", V * a * 0.7, pan=-0.2)
        if change:                                                         # crashes at the chord changes
            if r.random() < 0.2 + 0.4 * x:
                self.hit(b, 0, str(r.choice(["jing", "daluo", "bo", "xiaoluo"])), V * 0.4,
                         pan=float(r.uniform(-0.4, 0.4)))
            if x > 0.3 and r.random() < 0.12 * x:
                self.hit(b, 0, "tamtam", V * 0.35)
        bl = self.ramp(b, "bells")
        if bl and b % 16 in (0, 1):                                        # the alarm bell, rung hard
            for g, n in self.beats(b):
                self.hit(b, g, "bell", V * 0.2 * bl, pan=0.5)
                self.hit(b, g + 1, "bell", V * 0.14 * bl, pan=0.5)

    def timp(self, b):
        tr, x, r = self.tr, self.x(b), self.r
        v = self.V(b) * 0.8 * self.ramp(b, "timp")
        lo = self.timp_pitch(self.root(b))
        tr.add(tr.t(b, 0), "timpani", lo, 3.0, v, rr=True)
        for k, (g, n) in enumerate(self.beats(b)[1:]):
            if r.random() < 0.3 + 0.6 * x:
                tr.add(tr.t(b, g), "timpani", lo + (7 if k % 2 == 0 else 0), 3.0, v * 0.8, rr=True)

    def chaos(self, b):
        """Off the grid: steel on steel, splintering wood, things breaking everywhere, thicker as it goes."""
        tr, x, r = self.tr, self.x(b), self.r
        t0, L = tr.t(b, 0), tr.ps[b] * sum(tr.bar_groups[b])
        for _ in range(int(r.poisson(4 * x ** 1.5 * self.ramp(b, "chaos")))):
            s = str(r.choice(WAR_CHAOS_HITS))
            m = self.tuned_pitch("block", int(r.integers(0, 5))) if s == "block" else 0.0
            self.hit_t(t0 + r.uniform(0, L), s, r.uniform(0.15, 0.45) * (0.6 + 0.4 * x), pan=r.uniform(-0.9, 0.9), m=m)
        if r.random() < 0.3 * x:                                         # steel on steel (it rings: kept low)
            self.hit_t(t0 + r.uniform(0, L), "anvil", r.uniform(0.1, 0.22), pan=r.uniform(-0.7, 0.7))

    def tutti(self, t, b, big=1.0):
        """Everyone at once: the blow that lands after a torn-out beat."""
        tr = self.tr
        V = self.V(min(b, len(tr.bar_x) - 1)) * big
        for s, v, pan in (("wtaiko", 1.0, -0.2), ("beopgo", 0.9, 0.2), ("odaiko", 1.0, 0), ("tamtam", 0.5, 0), ("daluo", 0.5, -0.3),
                          ("bo", 0.45, 0.3), ("anvil", 0.4, 0.5), ("jing", 0.4, -0.5)):
            self.hit_t(t + abs(self.j(0.004)), s, min(1.0, V * v), pan=pan)
        root = tr.tonic + tr.roots[min(b, len(tr.roots) - 1)]
        tr.add(t, "timpani", self.timp_pitch(root), 3.0, min(1.0, V), rr=True)
        for iv in (0, 7, 12):
            tr.add(t + abs(self.j(0.004)), "trombones", self.at("trombones", root + iv, 50), 0.5, V, attack=0.02,
                   rr=True)
        tr.add(t, "tuba", self.at("tuba", root, 33), 0.6, V, attack=0.02, rr=True)
        tr.add(t, "horns", self.at("horns", root + 12, 62), 0.5, V * 0.9, attack=0.02, rr=True)
        for inst, iv, c in (("choir_b", 0, 48), ("choir_t", 7, 57), ("choir_a", 12, 64), ("choir_s", 19, 72)):
            tr.add(t + abs(self.j(0.006)), inst, self.at(inst, root + iv, c), 0.3, V * 0.8, vowel="a", players=3,
                   attack=0.015, rr=True)


def write_war(tr, r, pick):
    """War (^w): one long escalation. The tempo starts at 120–180 bpm and accelerates bar by bar to a
    fighting heart's rate (~195–210 bpm); every instrument and every drum enters at its own point, and the
    music tears itself apart a little more each bar. It ends in one last blow."""
    tr.name = f"{pick(*WAR_A)} {pick(*WAR_B)}"
    D = r.uniform(200.0, 250.0)
    bpm0 = r.uniform(120.0, 180.0)
    bpm1 = max(bpm0 + 25.0, r.uniform(195.0, 210.0))
    # ── the tempo and meter map ──
    groups, ps, xs, t = [], [], [], 0.0
    while t < D:
        x = t / D
        bpm = bpm0 + (bpm1 - bpm0) * x ** 1.3
        if groups and r.random() < 0.08 * x:
            bpm *= r.uniform(1.02, 1.05)                                   # a lurch forward
        g = [2, 2, 2, 2]
        if len(groups) >= 8 and r.random() < 0.03 + 0.4 * x ** 1.6:
            g = list(WAR_IRREGULAR[int(r.integers(len(WAR_IRREGULAR)))])
        groups.append(g)
        ps.append(30.0 / bpm)
        xs.append(min(1.0, x))
        t += ps[-1] * sum(g)
    nm = len(groups)                                                       # the battle; then the last blow rings
    for _ in range(3):
        groups.append([2, 2, 2, 2])
        ps.append(ps[nm - 1])
        xs.append(1.0)
    n = len(groups)
    tr.bar_groups, tr.ps, tr.bar_x = groups, ps, xs
    tr.starts = [0.0] + [float(v) for v in np.cumsum([p * sum(g) for p, g in zip(ps, groups)])]
    tr.gst = [[int(v) for v in np.cumsum([0] + g[:-1])] for g in groups]
    tr.beat_cum = [0] + [int(v) for v in np.cumsum([len(g) for g in groups])]
    tr.p, tr.groups, tr.bar_len = ps[0], groups[0], ps[0] * 8
    tr.tonic = tr.scale.tonic
    tr.nbars = n
    tr.sections = [Section("battle", 0, n, 1.0)]
    tr.bar_energy = [0.6 + 0.4 * x for x in xs]
    tr.bpm_range = (bpm0, bpm1)
    # ── harmony: phrygian power chords, then chromatic roots, faster changes, clusters ──
    roots, tones = [], []
    prog, k, b = WAR_PROGS[int(r.integers(len(WAR_PROGS)))], 0, 0
    while b < nm:
        x = xs[b]
        span = 2 if x < 0.4 or (x < 0.75 and r.random() < 0.5) else 1
        if x > 0.3 and r.random() < 0.55 * x:
            root = int(r.choice(WAR_CHAOS_ROOTS))
        else:
            root = prog[k % 4]
            k += 1
        if b % 16 == 0 and b and r.random() < 0.5:
            prog = WAR_PROGS[int(r.integers(len(WAR_PROGS)))]
        iv = [0, 7, 12]
        if x > 0.35 and r.random() < x:
            iv.insert(1, 3 if r.random() < 0.6 else 1)
        if x > 0.65 and r.random() < x:
            iv.insert(1, 6)
        if x > 0.85 and r.random() < 0.6 and 1 not in iv:
            iv.insert(1, 1)
        for _ in range(min(span, nm - b)):
            roots.append(root)
            tones.append(sorted(iv))
            b += 1
    roots += [0] * (n - nm)
    tones += [[0, 7, 12]] * (n - nm)
    tr.roots, tr.tones = roots, tones
    tr.chords = roots
    tr.chord_names = [pname(tr.tonic + a) + ("°" if 6 in iv else "m" if 3 in iv else "5") + ("♭9" if 1 in iv else "")
                      for a, iv in zip(roots, tones)]
    # ── who enters when (x), each layer at its own moment: no sections, a pile-up ──
    E = lambda lo, hi: float(r.uniform(lo, hi))
    enter = {"reeds": E(0.0, 0.08), "brass": E(0.0, 0.06), "snare": E(0.03, 0.12), "horns": E(0.06, 0.16),
             "timp": E(0.06, 0.18), "lead": E(0.08, 0.18), "violins": E(0.12, 0.25), "chaos": E(0.12, 0.25),
             "violas": E(0.18, 0.3), "chant": E(0.08, 0.18), "hands": E(0.2, 0.35), "throat": E(0.0, 0.06),
             "asia": E(0.25, 0.42), "strum": E(0.28, 0.42), "harps": E(0.3, 0.45), "jaw": E(0.3, 0.5),
             "buzz": E(0.32, 0.5), "winds": E(0.36, 0.52), "bells": E(0.4, 0.6), "falls": E(0.42, 0.58),
             "organ": E(0.5, 0.65), "screams": E(0.55, 0.7), "double": E(0.6, 0.72), "canon": E(0.68, 0.8),
             "poly": E(0.75, 0.85), "tritone": E(0.82, 0.92), "holes": 0.22,
             "sdrive": E(0.03, 0.12), "runs": E(0.12, 0.25), "unison": E(0.25, 0.4), "beopgo": E(0.0, 0.08),
             "odaiko": E(0.04, 0.16), "grunts": E(0.08, 0.2), "sygyt": E(0.3, 0.45), "mchoir": E(0.03, 0.12),
             "women": E(0.3, 0.45), "choir_riff": E(0.5, 0.65)}
    w = War(tr, r, enter)
    w.rider = [(float(r.uniform(-0.9, 0.9)), float(r.uniform(0, 0.4))) for _ in range(8)]
    riffs = [w.riff(), w.riff()]
    lead_inst, pos, canon_pos, trit_pos = pick(*WAR_LEADS), 0, None, None
    runs, b = [], 0                                                       # stretches of one chord (≤ 4 bars)
    while b < nm:
        L = 1
        while b + L < nm and roots[b + L] == roots[b] and tones[b + L] == tones[b] and L < 4:
            L += 1
        runs.append((b, L))
        b += L
    run_of = {i: (s, L) for s, L in runs for i in range(s, s + L)}
    holes = []
    for b in range(nm):
        x = xs[b]
        rs, rl = run_of[b]
        change = b == rs
        w.low(b, rs, rl)
        w.gallop(b)
        w.drums(b)
        w.war_drums(b)
        w.hooves(b)
        w.heart(b)
        if b % 8 == 0 and b and r.random() < 0.6:
            lead_inst = pick(*WAR_LEADS)
        if w.ramp(b, "brass"):
            w.stabs(b)
        if w.ramp(b, "horns"):
            w.calls(b)
        if w.ramp(b, "timp"):
            w.timp(b)
        nb = len(w.beats(b))
        if w.ramp(b, "lead"):
            pos = w.lead(b, riffs, lead_inst, pos)
        if w.ramp(b, "canon"):                                           # the riff again, two pulses behind
            canon_pos = w.lead(b, riffs, "violins", pos - nb if canon_pos is None else canon_pos, "canon")
        if x >= enter["tritone"]:                                         # and a tritone away
            trit_pos = w.lead(b, riffs, "violas", pos - nb if trit_pos is None else trit_pos, "tritone")
        elif w.ramp(b, "violas"):
            w.violas(b)
        if w.ramp(b, "violins"):
            w.violins_climb(b, rs, rl)
        if w.ramp(b, "sdrive"):
            w.string_drive(b)
        if w.ramp(b, "runs") and b % 2 == 1:
            w.string_runs(b)
        if w.ramp(b, "chant"):
            w.chant(b)
        if w.ramp(b, "screams"):
            w.screams(b, rs, rl)
        if w.ramp(b, "throat"):
            w.throat(b, rs, rl)
        if w.ramp(b, "grunts"):
            w.grunts(b)
        if w.ramp(b, "sygyt"):
            w.sygyt(b, rs, rl)
        if w.ramp(b, "mchoir"):
            w.war_choir(b, rs, rl)
        if w.ramp(b, "jaw"):
            w.jaw_riff(b)
        if w.ramp(b, "buzz"):
            w.buzz(b)
        if w.ramp(b, "strum"):
            w.strum(b)
        if w.ramp(b, "harps") and change and r.random() < 0.5:
            w.sweeps(b)
        if w.ramp(b, "winds"):
            w.shrieks(b)
        if w.ramp(b, "poly"):
            w.poly(b)
        w.metal(b, change)
        w.chaos(b)
        # a beat torn out of the bar: everything stops dead, then the blow lands on the next downbeat
        if x >= enter["holes"] and 8 < b < nm - 2 and (not holes or holes[-1][2] < b - 2) and \
                r.random() < 0.06 + 0.22 * x:
            g = tr.gst[b][-1] if r.random() < 0.7 else tr.gst[b][len(tr.gst[b]) // 2]
            holes.append((tr.t(b, g), tr.t(b + 1, 0), b))
    # the holes: drop what starts inside, cut what rings into them (the reverb tail stays: the field echoes)
    keep = []
    for e in tr.events:
        if any(h0 - 0.005 <= e.t < h1 - 0.005 for h0, h1, _ in holes):
            continue
        if e.inst not in ("drum", "timpani"):
            cut = next((h0 for h0, _, _ in holes if e.t < h0 < e.t + e.dur), None)
            if cut is not None:
                e.dur = max(0.04, cut - e.t)
        keep.append(e)
    tr.events = keep
    for t0, t1, b in holes:
        tr.add(t0, "drum", 0, t1 - t0, 0.5, sound="swell")                 # the air sucked in
        w.tutti(t1, b + 1)
    # ── the last blow, and what is left ──
    T = tr.t(nm, 0)
    tr.add(T - 1.2, "timpani", w.timp_pitch(tr.tonic), 3.0, 0.9, roll=1.2)
    tr.add(T - 1.2, "drum", 0, 1.2, 0.9, sound="swell")
    w.tutti(T, nm, 1.15)
    for k, v in enumerate((1.0, 0.9)):                                   # the great drums on the last blow
        w.hit_t(T + 0.02 * k, "odaiko", v)
        w.hit_t(T + 0.01 + 0.02 * k, "beopgo", v)
    dur = tr.t(n, 0) - T
    for inst, iv, c in (("basses", 0, 30), ("basses", 0, 36), ("cellos", 0, 48), ("violas", 7, 58),
                        ("violins", 12, 76), ("organ", 0, 48), ("organ", 1, 48), ("serpent", 0, 36), ("cbcl", 0, 38),
                        ("khuur", 12, 66), ("tagelharpa", 7, 62)):
        tr.add(T, inst, w.at(inst, tr.tonic + iv, c), dur * 0.8, 0.25 if inst == "organ" else 0.8, attack=0.02,
               bend=[(0, 0), (0.4, 0), (dur * 0.8, -1200)])                # everything collapses downwards
    for inst, iv, c in (("choir_s", 12, 76), ("choir_a", 7, 68), ("choir_t", 0, 57), ("choir_b", 0, 48)):
        tr.add(T, inst, w.at(inst, tr.tonic + iv, c), 2.5, 0.7, vowel="a", players=3, attack=0.02,
               bend=[(0, 0), (0.3, 0), (2.5, -1500)])
    tr.add(T, "voice", w.at("voice", tr.tonic, 38), dur * 0.7, 0.6, style="kargyraa", vowels=["a", "o", "u"])
    tt = T + 1.5
    for k, gap in enumerate((0.55, 0.85, 1.4, 0.0)):                      # the heart, failing
        w.hit_t(tt, "frame", 0.5 - 0.1 * k)
        w.hit_t(tt + 0.14 + 0.03 * k, "frame", 0.25 - 0.05 * k)
        tt += gap
    w.hit_t(T + 0.6, "bowl", 0.5, m=w.tuned_pitch("bowl", 0))
    w.hit_t(T + 0.05, "bell", 0.5, pan=0.4)
    tr.events.sort(key=lambda e: e.t)
    tr.lead, tr.second, tr.ember = "horns", "trombones", "harp"
    tr.colours = sorted({e.inst for e in tr.events})
    tr.drums_used = sorted({e.art.get("sound", "timpani") for e in tr.events if e.inst in ("drum", "timpani")})
    tr.holes = [(a, b_) for a, b_, _ in holes]
    tr.weather = "storm"
    return tr
