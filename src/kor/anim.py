"""Animation by time: clips, states, springs and tweens. Everything is driven by dt, so the same ticks give the same frames.

`Clip` is only data (frame names, durations, loop, events). Drawing doesn't need the host to follow it: kor.actors looks up the
frame on the GPU from a clip and a start time. The host needs to know when a state changes and when an event is due (a foot
lands, a blow strikes), and that is what this module works out: `Animator` for one character, `AnimatorBlock` for thousands,
both following the same `Machine`:

    m = Machine({"idle": clips["hero/idle"], "run": clips["hero/run"], "hit": clips["hero/hit"]},
                then={"hit": "idle"}, least={"hit": 0.2})      # a one-shot goes on by itself; not left before 0.2 s
    m.when("*", "hit", lambda h: h.hurt)                       # the first rule that holds wins
    m.when("idle", "run", lambda h: abs(h.vx) > 5).when("run", "idle", lambda h: abs(h.vx) <= 5)

    a = Animator(m);  for name in a.update(dt, hero): ...      # hero.hurt is a bool
    b = AnimatorBlock(m, 10000);  b.update(dt, crowd)          # crowd.hurt is an array: the same rules, no loop

An event fires exactly once each time its frame begins, also when one tick jumps over several frames or whole rounds.

A block drives kor.actors by what changed; between changes the GPU goes on by itself:

    clip = np.array([actors.clip("hero/" + s) for s in m.names])
    i = b.changed;  actors.set(h[i], clip=clip[b.state[i]], start=b.start[i])      # (if you stop() some: only where state ≥ 0)
    actors.flush(gbuffer, camera, t=b.now)"""

from __future__ import annotations

from bisect import bisect_right
import math

import numpy as np

EPS = 1e-9                                                    # 6 ticks of 1/60 s must reach 0.1 s whatever the rounding
_edition = 0                                                  # counts live edits of clips (see Clip.become)


class Clip:
    """Frames (sprite names) and how long each shows, in seconds. events: {frame number: name or names}."""

    def __init__(self, frames, durations=0.1, loop=True, events=None):
        self.frames = (frames,) if isinstance(frames, str) else tuple(frames)
        d = np.broadcast_to(np.asarray(durations, np.float64), len(self.frames)) if np.ndim(durations) == 0 else durations
        self.durations = tuple(float(x) for x in d)
        if not self.frames or len(self.durations) != len(self.frames) or not all(0 < x < math.inf for x in self.durations):
            raise ValueError(f"a clip needs frames, and a duration above 0 for each: {self.frames}, {self.durations}")
        self.loop = bool(loop)
        self.events = {int(k): (v,) if isinstance(v, str) else tuple(v) for k, v in (events or {}).items()}
        if any(not 0 <= k < len(self.frames) for k in self.events):
            raise ValueError(f"events at frames that don't exist: {sorted(self.events)} of {len(self.frames)}")
        self.ends = tuple(np.cumsum(self.durations).tolist())
        self.length = self.ends[-1]

    def index(self, t):
        """Which frame shows t seconds after the start."""
        t += EPS
        t = t % self.length if self.loop else t
        return min(bisect_right(self.ends, t), len(self.frames) - 1)

    def at(self, t):
        return self.frames[self.index(t)]

    def done(self, t):
        return not self.loop and t + EPS >= self.length

    def __iter__(self):
        """frames, durations, loop: what kor.actors.Actors.set_clips() takes."""
        return iter((self.frames, self.durations, self.loop))

    def with_(self, **changes):
        """A copy with other `durations`, `loop` or `events` (a file knows no game events, for example)."""
        return Clip(**{"frames": self.frames, "durations": self.durations, "loop": self.loop, "events": self.events, **changes})

    def become(self, other):
        """Takes over another clip's content, so that all who hold this one see it (live reload)."""
        global _edition
        self.__dict__.update(other.__dict__)
        _edition += 1

    def __repr__(self):
        return f"Clip({len(self.frames)} frames, {self.length:.3g} s{', loop' if self.loop else ''}: {self.frames[0]} …)"


# ── states ──
class Machine:
    """States (name → Clip) and how one leads to another. Holds no moving parts, so any number of animators can share it.
    then: what follows a one-shot clip when it ends. least: seconds before a rule may leave a state."""

    def __init__(self, clips, start=None, then=None, least=None):
        self.clips, self.names = dict(clips), list(clips)
        self.ids = {k: i for i, k in enumerate(self.names)}
        self.start = self.ids[start if start is not None else self.names[0]]
        self.then = {self.ids[k]: self.ids[v] for k, v in (then or {}).items()}
        for k in self.then:
            if self.clips[self.names[k]].loop:
                raise ValueError(f"state {self.names[k]!r} loops, so nothing can follow its end")
        self.least = [0.0] * len(self.names)
        for k, v in (least or {}).items():
            self.least[self.ids[k]] = v
        self.rules = []                                       # (from: bool per state, to, condition)
        self.edition = -1

    def when(self, states, to, condition):
        """In any of `states` (a name, several, or "*"), go to `to` once condition(subject) holds. Rules are tried in the order
        they were added, and a state never leads to itself (use play() to start one afresh)."""
        states = self.names if states == "*" else (states,) if isinstance(states, str) else states
        ok = [False] * (len(self.names) + 1)                  # the last one is for free slots of a block: state −1
        for s in states:
            ok[self.ids[s]] = True
        ok[self.ids[to]] = False
        self.rules.append((ok, self.ids[to], condition, np.array(ok)))
        return self

    def tables(self):
        """What is due when in each state: `marks`, a list of (seconds, event name or None for the end) per state. The same
        flat for blocks. Made again after a clip changed."""
        if self.edition != _edition:
            self.edition = _edition
            self.marks = []
            for i, k in enumerate(self.names):
                c = self.clips[k]
                m = [((c.ends[f - 1] if f else 0.0), e) for f in sorted(c.events) for e in c.events[f]]
                self.marks.append(m + [(c.length, None)] if i in self.then and not c.loop else m)
            flat = [x for m in self.marks for x in m]
            self.events = sorted({e for _, e in flat if e is not None})
            n = np.array([len(m) for m in self.marks] + [0])
            self.a_n, self.a_first = n, np.cumsum(n) - n
            self.a_time = np.array([t for t, _ in flat] + [0.0])
            self.a_event = np.array([-1 if e is None else self.events.index(e) for _, e in flat] + [-1])
            self.a_length = np.array([self.clips[k].length for k in self.names] + [math.inf])
            self.a_loop = np.array([self.clips[k].loop for k in self.names] + [False])
            self.a_least = np.array(self.least + [math.inf])
            self.a_then = np.array([self.then.get(i, -1) for i in range(len(self.names))] + [-1])
        return self

    def passed(self, state, t):
        """How many events lie before t (for taking up a state in the middle). The end never counts as passed, or a state cut
        shorter by a live edit would last for ever."""
        c, m, t = self.clips[self.names[state]], self.marks[state], max(t, 0.0)   # (< 0: it is yet to begin)
        rounds, r = divmod(t, c.length) if c.loop else (0, t)
        return int(rounds) * len(m) + sum(x < r - EPS for x, e in m if e is not None)


class Animator:
    """One subject's place in a Machine."""

    def __init__(self, machine):
        self.machine, self.now, self.speed = machine.tables(), 0.0, 1.0   # speed: < 1 slows everything down
        self.edition = machine.edition
        self._enter(machine.start, 0.0)

    def _enter(self, state, at, passed=0):
        self.id, self.start, self.cursor = state, at, passed

    def play(self, state, restart=True, ahead=0.0):
        """Go to a state now, whatever the rules say. ahead: begin this many seconds into it (< 0: in so many)."""
        i = self.machine.ids[state]
        if restart or i != self.id:
            self._enter(i, self.now - ahead, self.machine.passed(i, ahead) if ahead else 0)

    def update(self, dt, subject=None):
        """One tick. Returns the names of the events that came due, in order."""
        m, fired = self.machine.tables(), []
        if self.edition != m.edition:                         # a clip was edited: go on from here without firing twice
            self.edition = m.edition
            self.cursor = m.passed(self.id, self.now - self.start + 2 * EPS)
        self.now += dt * self.speed
        self._run(m, fired)
        if self.now - self.start >= m.least[self.id] - EPS:
            for ok, to, condition, _ in m.rules:
                if ok[self.id] and condition(subject):
                    self._enter(to, self.now)
                    self._run(m, fired)
                    break
        return fired

    def _run(self, m, fired):
        while marks := m.marks[self.id]:
            c = m.clips[m.names[self.id]]
            rounds, k = divmod(self.cursor, len(marks))
            if rounds and not c.loop:
                break
            t, event = marks[k]
            if self.start + rounds * c.length + t > self.now + EPS:
                break
            self.cursor += 1
            if event is None:                                 # the next state began when this one ended, not at this tick
                self._enter(m.then[self.id], self.start + c.length)
            else:
                fired.append(event)

    @property
    def state(self):
        return self.machine.names[self.id]

    @property
    def clip(self):
        return self.machine.clips[self.state]

    @property
    def t(self):
        """Seconds in this state."""
        return self.now - self.start

    @property
    def frame(self):
        """The sprite's name."""
        return self.clip.at(self.t)

    @property
    def done(self):
        return self.clip.done(self.t)


class AnimatorBlock:
    """n subjects in one Machine, as arrays: `state` (index into machine.names, −1: a free slot) and `start` (on the block's
    clock `now`). A tick costs a few comparisons over the arrays; only subjects with something due are looked at closer."""

    def __init__(self, machine, n, active=True):
        m = self.machine = machine.tables()
        self.n, self.now, self.edition = n, 0.0, m.edition
        self.state = np.full(n, m.start if active else -1, np.int32)
        self.start = np.zeros(n)
        self.cursor = np.zeros(n, np.int64)
        self.due, self.free = np.full(n, np.inf), np.full(n, np.inf)   # when the next event is, and rules may move them on
        self.may = []                                         # per rule: whose state it applies to
        self.changed = np.arange(n) if active else np.arange(0)   # whose state or start changed in the last update()
        self._touched = []
        self._enter(self.changed, m.start, 0.0)
        self._schedule(np.arange(n))

    def _schedule(self, who):
        """Notes when the next event is due, so that a tick has to look at nobody else."""
        m, s, c = self.machine, self.state[who], self.cursor[who]
        n = m.a_n[s]
        rounds, k = np.divmod(c, np.maximum(n, 1))
        t = self.start[who] + rounds * np.where(m.a_loop[s], m.a_length[s], 0.0) + m.a_time[m.a_first[s] + np.minimum(k, n)]
        self.due[who] = np.where((n == 0) | ((rounds > 0) & ~m.a_loop[s]), np.inf, t)

    def _enter(self, who, state, at):
        m = self.machine
        self.state[who], self.start[who], self.cursor[who] = state, at, 0
        self.free[who] = at + m.a_least[state]
        for may, (_, _, _, ok) in zip(self.may, m.rules):
            may[who] = ok[state]
        self._touched.append(who)

    def play(self, who, state, restart=True, ahead=0.0):
        """who: indices or a mask. ahead: seconds into the state, a number or one each (so that a crowd isn't in step)."""
        who, i = self._indices(who), self.machine.ids[state]
        ahead = np.broadcast_to(np.asarray(ahead, np.float64), who.shape)
        if not restart:
            new = self.state[who] != i
            who, ahead = who[new], ahead[new]
        self._enter(who, i, self.now - ahead)
        self._resume(who[ahead > 0])
        self._schedule(who)

    def stop(self, who):
        """Frees slots: nothing more happens there until play()."""
        who = self._indices(who)
        self._enter(who, -1, self.now)
        self._schedule(who)

    def _indices(self, who):
        who = np.atleast_1d(np.asarray(who))
        return np.flatnonzero(who) if who.dtype == bool else who.astype(np.int64)

    def _resume(self, who, extra=0.0):
        """Sets the cursors to where the time is, as Machine.passed()."""
        m = self.machine
        for s in np.unique(self.state[who]):
            if s >= 0 and m.marks[s]:
                w = who[self.state[who] == s]
                t, times = np.maximum(self.now - self.start[w] + extra, 0), np.array([x for x, e in m.marks[s] if e is not None])
                rounds, r = np.divmod(t, m.a_length[s]) if m.a_loop[s] else (np.zeros(len(w)), t)
                self.cursor[w] = rounds.astype(np.int64) * len(m.marks[s]) + np.searchsorted(times, r - EPS)

    def update(self, dt, subjects=None):
        """One tick; the rules get `subjects` and return a bool array of length n. Returns {event name: indices} (an index comes
        twice if it was due twice)."""
        m, fired = self.machine.tables(), {}
        if self.edition != m.edition:
            self.edition = m.edition
            everyone = np.arange(self.n)
            self._resume(everyone, 2 * EPS)
            self._schedule(everyone)
        self.now += dt
        self._run(np.flatnonzero(self.due <= self.now + EPS), fired)
        if m.rules:
            if len(self.may) != len(m.rules):                 # (rules may still be added)
                self.may = [ok[self.state] for *_, ok in m.rules]
            free = self.free <= self.now + EPS
            for may, (_, to, condition, _) in zip(self.may, m.rules):
                who = np.flatnonzero(may & free & condition(subjects))
                if who.size:
                    free[who] = False
                    self._enter(who, to, self.now)
                    self._schedule(who)
                    self._run(who[self.due[who] <= self.now + EPS], fired)
        t, self._touched = self._touched, []
        self.changed = np.unique(np.concatenate(t)) if t else np.arange(0)
        return {k: np.concatenate(v) for k, v in fired.items()}

    def _run(self, who, fired):
        m = self.machine
        while who.size:
            s = self.state[who]
            e = m.a_event[m.a_first[s] + self.cursor[who] % m.a_n[s]]
            self.cursor[who] += 1
            for i in np.flatnonzero(np.bincount(e + 1)) - 1:  # (np.unique takes ten times as long)
                w = who[e == i]
                if i >= 0:
                    fired.setdefault(m.events[i], []).append(w)
                else:
                    self._enter(w, m.a_then[self.state[w]], self.start[w] + m.a_length[self.state[w]])
            self._schedule(who)
            who = who[self.due[who] <= self.now + EPS]

    @property
    def t(self):
        return self.now - self.start

    @property
    def done(self):
        """Mask: one-shots that have ended (and have nothing to go on to)."""
        m = self.machine
        return ~m.a_loop[self.state] & (self.now - self.start >= m.a_length[self.state] - EPS)


# ── values that move ──
class Spring:
    """A value on a spring: squash, recoil, a camera that catches up. Solved exactly for any dt, so it never blows up and
    doesn't depend on the tick rate. freq: swings per second; damping: 1 settles without overshoot, 0.3 wobbles.
    value, target: numbers or arrays (one spring per element)."""

    def __init__(self, value=0.0, target=None, freq=3.0, damping=0.5):
        self.value = np.array(value, np.float64) if np.ndim(value) else float(value)
        self.target = value if target is None else target
        self.velocity = self.value * 0.0
        self.freq, self.damping = freq, damping
        self._for = None

    def kick(self, velocity):
        self.velocity = self.velocity + velocity
        return self

    def update(self, dt):
        if self._for != (dt, self.freq, self.damping):        # the step is linear: four numbers per dt
            self._for = dt, self.freq, self.damping
            self._step = _spring_step(dt, math.tau * self.freq, self.damping)
        a, b, c, d = self._step
        x, v = self.value - self.target, self.velocity
        self.value, self.velocity = self.target + (a * x + b * v), c * x + d * v
        return self.value


def _spring_step(t, w, z):
    """x, v after t seconds of x'' = −w² x − 2 z w x', as (a, b, c, d): x₁ = a x + b v, v₁ = c x + d v."""
    if abs(z - 1) < 1e-4:
        e = math.exp(-w * t)
        return e * (1 + w * t), e * t, -e * w * w * t, e * (1 - w * t)
    if z < 1:
        q = w * math.sqrt(1 - z * z)
        e, c, s = math.exp(-z * w * t), math.cos(q * t), math.sin(q * t) / q
        return e * (c + z * w * s), e * s, -e * w * w * s, e * (c - z * w * s)
    q = w * math.sqrt(z * z - 1)
    r, s = q - z * w, -q - z * w
    er, es = math.exp(r * t), math.exp(s * t)
    return (r * es - s * er) / (r - s), (er - es) / (r - s), r * s * (es - er) / (r - s), (r * er - s * es) / (r - s)


def _bounce(t):                                               # the "out" form: four parabolas
    t = np.asarray(t, np.float64)
    n = 7.5625
    return np.where(t < 1 / 2.75, n * t * t, np.where(t < 2 / 2.75, n * (t - 1.5 / 2.75) ** 2 + 0.75,
                    np.where(t < 2.5 / 2.75, n * (t - 2.25 / 2.75) ** 2 + 0.9375, n * (t - 2.625 / 2.75) ** 2 + 0.984375)))


_IN = {"quad": lambda t: t * t, "cubic": lambda t: t * t * t, "quart": lambda t: t ** 4,
       "sine": lambda t: 1 - np.cos(t * math.pi / 2), "expo": lambda t: (2 ** (10 * t) - 1) / 1023,
       "back": lambda t: t * t * (2.70158 * t - 1.70158),
       "elastic": lambda t: -(2 ** (10 * t) - 1) / 1023 * np.sin((t - 1.075) * math.tau / 0.3),
       "bounce": lambda t: 1 - _bounce(1 - t)}
EASE = {"linear": lambda t: t, "smooth": lambda t: t * t * (3 - 2 * t)}
for _k, _f in _IN.items():
    EASE["in_" + _k] = _f
    EASE["out_" + _k] = lambda t, f=_f: 1 - f(1 - t)
    EASE["in_out_" + _k] = lambda t, f=_f: np.where(t < 0.5, f(2 * t) / 2, 1 - f(2 - 2 * t) / 2)


def ease(name, t):
    """How far a movement has come at t (0 … 1, clamped): 0 at 0, 1 at 1. name: linear, smooth, or in_/out_/in_out_ + quad,
    cubic, quart, sine, expo, back, elastic, bounce. Numbers or arrays."""
    y = EASE[name](np.clip(t, 0.0, 1.0))
    return y if np.ndim(t) else float(y)


class Tween:
    """From a to b (numbers or arrays) in `duration` seconds, after `delay`."""

    def __init__(self, a, b, duration, how="out_cubic", delay=0.0):
        if how not in EASE:
            raise ValueError(f"no easing called {how!r}; there are {', '.join(EASE)}")
        self.a, self.b = (np.asarray(x, np.float64) if np.ndim(x) else x for x in (a, b))
        self.duration, self.how, self.delay, self.t = duration, how, delay, 0.0

    def update(self, dt):
        self.t += dt
        return self.value

    @property
    def value(self):
        return self.a + (self.b - self.a) * ease(self.how, (self.t - self.delay + EPS) / max(self.duration, EPS))

    @property
    def done(self):
        return self.t + EPS >= self.delay + self.duration
