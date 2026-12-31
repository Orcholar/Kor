"""Game audio: sound effects over generative music, in one output stream.

`Mixer` plays short `Sound`s at once (voices with gain, pan and pitch) and crossfades between music *decks*. A deck is a
kor.audio.Engine: it renders ahead on its own thread and the mixer pulls from it, so don't call its start_output().
`RemoteComposer` runs a composer in another process. Synthesis is CPU-heavy and holds the GIL, which would cost a game
frames; Engine can't tell the difference (it only calls next_bar and restart_at). The sound comes back through shared
memory: numpy copies that without the GIL, while unpickling a bar would hold up the game for half a millisecond."""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
from multiprocessing.shared_memory import SharedMemory

import numpy as np

from .audio import Engine, Timeline
from .music.core import SR

F32 = np.float32


class Sound:
    """A short stereo sample at 44.1 kHz, from a mono (n,) or stereo (n, 2) array."""
    __slots__ = ("data",)

    def __init__(self, data):
        a = np.asarray(data, F32)
        self.data = np.ascontiguousarray(np.repeat(a[:, None], 2, 1) if a.ndim == 1 else a)

    def pitched(self, ratio):
        n = max(1, int(len(self.data) / ratio))
        at, src = np.arange(n) * ratio, np.arange(len(self.data))
        return np.column_stack([np.interp(at, src, self.data[:, c]) for c in (0, 1)]).astype(F32)


class Deck:
    def __init__(self, engine):
        self.engine = engine
        self.gain = self.target = 0.0
        self.rate = 1.0                                       # gain change per second


class Mixer:
    VOICES = 32

    def __init__(self, sfx=0.8, music=0.6):
        self.lock = threading.Lock()
        self.voices = []                                      # [data, position, left, right]
        self.decks: dict[str, Deck] = {}
        self.current = None
        self.sfx, self.music = sfx, music                     # volumes: set them at any time
        self._was = [sfx, music]                              # … and pull() glides there, so nothing clicks
        self.stream = None
        self.running = False
        self.backend = "off"
        self.latency = 0.0

    # ── sounds ──
    def play(self, sound, gain=1.0, pan=0.0, pitch=1.0):
        """pan −1 … 1. With every voice busy, the one nearest its end makes room."""
        if not self.running:
            return
        data = sound.data if pitch == 1.0 else sound.pitched(pitch)
        a = (min(1.0, max(-1.0, pan)) + 1) * np.pi / 4
        v = [data, 0, gain * np.cos(a) * 2 ** 0.5, gain * np.sin(a) * 2 ** 0.5]
        with self.lock:
            if len(self.voices) >= self.VOICES:
                self.voices.remove(min(self.voices, key=lambda q: len(q[0]) - q[1]))
            self.voices.append(v)

    # ── music ──
    def add_deck(self, name, composer):
        self.decks[name] = Deck(Engine(composer, Timeline(), 100))

    def play_music(self, name, fade=3.0):
        """Crossfade to a deck (None: fade to silence). A silent deck stops where it is and resumes there."""
        if name is not None and name not in self.decks:
            raise KeyError(name)
        with self.lock:
            self.current = name
            for k, d in self.decks.items():
                d.target, d.rate = float(k == name), 1 / max(fade, 1e-3)

    def beat(self):
        """(info, last kick, position) of the current deck in samples; (None, None, 0) without music."""
        d = self.decks.get(self.current)
        if d is None:
            return None, None, 0
        pos = d.engine.position()
        info, kick, _ = d.engine.tl.at(pos)
        return info, kick, pos

    # ── output ──
    def pull(self, n):
        # runs ~40–100 times a second beside the game, holding the GIL: numbers where nothing glides, no spare arrays
        out = np.zeros((n, 2), F32)
        with self.lock:
            for v in self.voices:
                data, p, gl, gr = v
                k = min(n, len(data) - p)
                out[:k] += data[p:p + k] * np.array((gl, gr), F32)
                v[1] = p + k
            sfx = self._volume(0, self.sfx, n)
            if self.voices:
                self.voices = [v for v in self.voices if v[1] < len(v[0])]
                out *= sfx
            music = self._volume(1, self.music, n)
            for d in self.decks.values():
                if d.gain == 0.0 and d.target == 0.0:
                    continue
                if d.target > 0 and d.gain == 0.0 and not d.engine.ready():
                    continue                                  # still composing: come in once there is music
                step = d.rate * n / SR
                g1 = min(d.target, d.gain + step) if d.target > d.gain else max(d.target, d.gain - step)
                x = d.engine.pull(n)
                x *= F32(g1) if g1 == d.gain else np.linspace(d.gain, g1, n, dtype=F32)[:, None]
                x *= music
                out += x
                d.gain = g1
        # transparent up to ±0.7, then a soft knee that never passes ±1
        if out.max(initial=0.0) > 0.7 or out.min(initial=0.0) < -0.7:
            over = np.abs(out) > 0.7
            x = out[over]
            out[over] = np.sign(x) * (0.7 + 0.3 * np.tanh((np.abs(x) - 0.7) / 0.3))
        return out

    def _volume(self, i, now, n):
        was, self._was[i] = self._was[i], now
        return F32(now) if was == now else np.linspace(was, now, n, dtype=F32)[:, None]

    def start(self, silent=False):
        self.running = True
        if not silent:
            try:
                self._open()
                return self
            except Exception as e:                            # no device: the game goes on without sound
                self.error = e
        self.backend = "silent"
        threading.Thread(target=self._silent_clock, daemon=True).start()
        return self

    def _open(self):
        import sounddevice as sd

        def cb(outdata, frames, _t, _status):
            outdata[:] = self.pull(frames)

        kw = dict(samplerate=SR, channels=2, dtype="float32", callback=cb, latency=0.05)
        if os.name == "nt":                                   # PortAudio defaults to MME (~100+ ms); WASAPI is prompt
            try:
                api = next(a for a in sd.query_hostapis() if "WASAPI" in a["name"])
                self.stream = sd.OutputStream(device=api["default_output_device"],
                                              extra_settings=sd.WasapiSettings(auto_convert=True), **kw)
                self.backend = "wasapi"
            except Exception:
                self.stream = None
        if self.stream is None:
            self.stream = sd.OutputStream(**kw)
            self.backend = "sounddevice"
        self.stream.start()
        self.latency = float(self.stream.latency)
        for d in self.decks.values():
            d.engine.latency = self.latency

    def _silent_clock(self):
        nxt = time.monotonic()
        while self.running:
            self.pull(1024)
            nxt += 1024 / SR
            time.sleep(max(0.0, nxt - time.monotonic()))

    def close(self):
        self.running = False
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        for d in self.decks.values():
            d.engine.running = False
            if hasattr(d.engine.c, "close"):
                d.engine.c.close()


def _composer(seed, style):
    from .music import Composer
    return Composer(np.random.default_rng(seed), style)


def _give_way():
    """This process has seconds to spare, the game's next frame has not: let it wait when both want a core."""
    try:
        if os.name == "nt":
            import ctypes
            k = ctypes.WinDLL("kernel32")
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)     # BELOW_NORMAL_PRIORITY_CLASS
        else:
            os.nice(5)
    except (OSError, AttributeError):
        pass


def _serve(conn, factory, args):
    try:
        _give_way()
        c, block = factory(*args), None
        while True:
            name, a = conn.recv()
            r = getattr(c, name)(*a)
            if name == "next_bar":                            # the sound goes into shared memory, the rest through the pipe
                audio, info = np.asarray(r[0], F32), r[1]
                if block is None or block.size < audio.nbytes:
                    new = SharedMemory(create=True, size=audio.nbytes * 3 // 2 + 1)    # the game's side removes it
                    if block is not None:
                        block.close()
                    block = new
                np.ndarray(audio.shape, F32, block.buf)[:] = audio
                r = (block.name, audio.shape), info
            conn.send(r)
    except (EOFError, OSError, KeyboardInterrupt):            # the game closed the pipe or is gone
        pass


class RemoteComposer:
    """A composer in its own process. The default factory is kor.music.Composer(rng(seed), style); any picklable
    module-level function returning an object with next_bar() and restart_at() works.
    The app's entry point needs the usual `if __name__ == "__main__":` guard (processes are spawned)."""

    def __init__(self, seed=None, style=None, factory=_composer, args=None):
        ctx = multiprocessing.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_serve, args=(child, factory, args if args is not None else (seed, style)),
                                daemon=True)
        self.proc.start()
        child.close()
        self.block = None                                     # the shared memory the last bar came in
        self.pos = 0

    def _call(self, name, *a):
        self.conn.send((name, a))
        return self.conn.recv()

    def next_bar(self):
        try:
            (name, shape), info = self._call("next_bar")
            if self.block is None or self.block.name != name:
                self._drop_block()
                self.block = SharedMemory(name)
            audio = np.ndarray(shape, F32, self.block.buf).copy()     # it is ours until we ask for the next one
        except (EOFError, OSError):                           # closed, or the process died: silence, not a crash
            audio, info = np.zeros((SR, 2), F32), {"start": self.pos, "length": SR}
        self.pos = info["start"] + info["length"]
        return audio, info

    def restart_at(self, pos):
        self.pos = pos
        try:
            self._call("restart_at", pos)
        except (EOFError, OSError):
            pass

    def _drop_block(self):
        if self.block is not None:
            self.block.close()
            self.block.unlink()
            self.block = None

    def close(self):
        self.proc.terminate()
        self.proc.join(1)
        self.conn.close()
        try:
            self._drop_block()
        except BufferError:                                   # the engine's thread is copying from it right now
            pass
