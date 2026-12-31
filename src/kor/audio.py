"""Audio output and the timeline the visuals follow.

`Engine` renders music ahead on a worker thread (any object with `next_bar() -> (audio, info)`, e.g.
`kor.music.Composer`) and plays it through sounddevice, or pipes it to mpv/ffplay, or runs silent.
`Timeline` keeps each bar's info and event times by sample, so the visuals can ask what is playing now."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from collections import deque

import numpy as np

from .music import SR

IS_WIN = os.name == "nt"


class Timeline:
    """What is playing when: bar info plus event times by sample — kicks and snares, and for the visuals the
    lead's note onsets, plucked embers, fire-crackle pops and chord changes."""

    EVENTS = ("kicks", "snares", "leads", "plucks", "pops", "chords")

    def __init__(self):
        self.lock = threading.Lock()
        self.bars = deque()
        self.ev = {k: deque() for k in self.EVENTS}

    @property
    def kicks(self):
        return self.ev["kicks"]

    @property
    def snares(self):
        return self.ev["snares"]

    def add(self, info):
        with self.lock:
            self.bars.append(info)
            for k in self.EVENTS:
                self.ev[k].extend(info.get(k, ()))

    @staticmethod
    def _pos(e):
        return e[0] if isinstance(e, tuple) else e

    def drop_after(self, s):
        with self.lock:
            for d in self.ev.values():
                while d and self._pos(d[-1]) >= s:
                    d.pop()
            while self.bars and self.bars[-1]["start"] >= s:
                self.bars.pop()

    def last(self, kind, s):
        """The latest event of `kind` at or before sample s (None if none)."""
        with self.lock:
            return next((e for e in reversed(self.ev[kind]) if self._pos(e) <= s), None)

    def at(self, s):
        with self.lock:
            old = s - 8 * SR
            while len(self.bars) > 1 and self.bars[1]["start"] < old:
                self.bars.popleft()
            for d in self.ev.values():
                while d and self._pos(d[0]) < old:
                    d.popleft()
            info = next((b for b in reversed(self.bars) if b["start"] <= s), None)
            lk = next((k for k in reversed(self.ev["kicks"]) if k <= s), None)
            ls = next((k for k in reversed(self.ev["snares"]) if k <= s), None)
        return info, lk, ls


class Engine:
    AHEAD = 12.0  # seconds rendered ahead of playback (a bar where many long notes start can take ~4 s)

    def __init__(self, composer, timeline, volume):
        self.c, self.tl = composer, timeline
        self.lock = threading.Lock()
        self.chunks = deque()
        self.queued = self.played = 0
        self.clock = time.monotonic()
        self.latency = 0.0
        self.paused = False
        self.volume = volume / 100
        self.skip = False
        self.running = True
        self.underruns = 0          # pulls the render thread couldn't fill (music rendering fell behind)
        self.backend = "silent"
        threading.Thread(target=self._produce, daemon=True).start()

    def _produce(self):
        while self.running:
            if self.skip:
                with self.lock:
                    self.chunks.clear()
                    self.queued = 0
                    pos = self.played
                self.tl.drop_after(pos)
                self.c.restart_at(pos)
                self.skip = False
            if self.queued < self.AHEAD * SR:
                audio, info = self.c.next_bar()
                with self.lock:
                    if self.skip:
                        continue
                    self.chunks.append(audio)
                    self.queued += len(audio)
                self.tl.add(info)
            else:
                time.sleep(0.1)             # (each look takes the GIL from the render loop for a moment)

    def ready(self):
        return self.queued > SR

    def pull(self, n):
        out = np.zeros((n, 2), np.float32)
        with self.lock:
            self.clock = time.monotonic()
            if self.paused:
                return out
            got = 0
            while got < n and self.chunks:
                ch = self.chunks[0]
                k = min(n - got, len(ch))
                out[got:got + k] = ch[:k]
                if k == len(ch):
                    self.chunks.popleft()
                else:
                    self.chunks[0] = ch[k:]
                got += k
            if got < n and self.running:
                self.underruns += 1
            self.queued -= got
            self.played += got
            vol = self.volume
        if vol != 1.0:
            out *= vol
        return out

    def position(self):
        with self.lock:
            p, clk, paused = self.played, self.clock, self.paused
        if not paused:
            p += min(time.monotonic() - clk, 0.1) * SR
        return p - self.latency * SR

    # ── outputs ──
    def start_output(self, silent=False):
        if not silent:
            try:
                import sounddevice as sd

                def cb(outdata, frames, _t, _status):
                    outdata[:] = self.pull(frames)

                self.stream = sd.OutputStream(samplerate=SR, channels=2, dtype="float32",
                                              blocksize=2048, latency="high", callback=cb)
                self.stream.start()
                self.latency = float(self.stream.latency)
                self.backend = "sounddevice"
                return
            except Exception:
                pass
            for cmd in (["mpv", "--no-video", "--no-terminal", "--cache=no",
                         "--demuxer=rawaudio", "--demuxer-rawaudio-format=s16le",
                         f"--demuxer-rawaudio-rate={SR}", "--demuxer-rawaudio-channels=2", "-"],
                        ["ffplay", "-nodisp", "-loglevel", "quiet", "-f", "s16le",
                         "-ar", str(SR), "-ac", "2", "-i", "-"]):
                if shutil.which(cmd[0]):
                    flags = subprocess.CREATE_NO_WINDOW if IS_WIN else 0
                    self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                                 stdout=subprocess.DEVNULL,
                                                 stderr=subprocess.DEVNULL, creationflags=flags)
                    self.latency = 0.45  # pipe + player buffering, roughly
                    self.backend = cmd[0]
                    threading.Thread(target=self._pipe_writer, daemon=True).start()
                    return
        self.backend = "silent"
        threading.Thread(target=self._silent_clock, daemon=True).start()

    def _pipe_writer(self):
        try:
            while self.running and self.proc.poll() is None:
                pcm = (np.clip(self.pull(2048), -1, 1) * 32767).astype("<i2")
                self.proc.stdin.write(pcm.tobytes())
        except (BrokenPipeError, OSError, ValueError):
            pass

    def _silent_clock(self):
        nxt = time.monotonic()
        while self.running:
            self.pull(1024)
            nxt += 1024 / SR
            time.sleep(max(0.0, nxt - time.monotonic()))

    def close(self):
        self.running = False
        if getattr(self, "stream", None):
            self.stream.stop()
            self.stream.close()
        if getattr(self, "proc", None):
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            self.proc.terminate()
            try:
                self.proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
