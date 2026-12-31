"""Pictures, animations and sounds from a folder, by name; what an artist saves shows in the running game.

    assets = Assets("art", draw=draw_sprites)      # draw(sheet) adds the sprites made by code; may be left out
    sheet = assets.sheet(dev)                      # both kinds in one atlas; a file wins over a code-drawn sprite of its name
    actors = Actors(sheet, clips=assets.clips)
    assets.on_reload(lambda names: actors.set_clips(assets.clips))
    ... mixer.play(assets.sounds["hit"]) ...
    assets.poll()                                  # once a tick while developing; without it nothing is watched

A name is the path without its extension: art/trees/pine.png is "trees/pine". A file of several frames gives the sprites
"hero/0", "hero/1" … ("hero" is the first), the clip "hero" and one clip per tag: "hero/run".

.aseprite, .ase   see kor.aseprite. Layers called normal, glow, gloss and solid are material maps (white = 1 in the last two).
                  The pivot of a slice is the origin (else: bottom centre). A cel's user-data text names events: "step, dust"
                  (a linked cel has none of its own).
.png              one frame, or a grid of them if name.json says so. Maps: name.normal.png, name.glow.png, .gloss.png, .solid.png.
.wav              any PCM or float, converted to 44.1 kHz. .ogg and .flac need the package `soundfile`.
name.json         for either kind of picture, all optional: "origin": [x, y], "normal": "auto", "gloss", "solid", "glow_strength":
                  numbers, "durations" (s, one or a list), "loop", "events": {"frame": "name"}, and for a PNG "frame": [w, h] and
                  "count". "clips": {"run": [0, 1, 2]} or {"run": {"frames", "durations", "loop", "events"}}: a new clip, or
                  changes to a tag of that name; events count from the first frame of the clip.
defaults.json     the same, for all pictures in its folder and the folders below that don't say otherwise: {"normal": "auto"}
                  gives whatever is drawn there a shape in the light. The nearest one counts.

If several kinds have one name, .aseprite wins over .ase over .png, and .wav over .flac over .ogg.

Reloading: a thread looks at times and sizes four times a second and reads what changed; poll() takes over what is ready and
builds the atlas again in the same Sheet, so names, clips and Sound objects stay valid (Regions kept from before don't). A file
that can't be read (half saved, or damaged) changes nothing and is tried again; `errors` says why. What is deleted stays until
the next start, so a name never dies under a running game."""

from __future__ import annotations

import io
import json
import math
import os
import struct
import sys
import threading
import time
import weakref

import numpy as np

from . import aseprite
from .anim import Clip
from .util import F32

MAPS = aseprite.MATERIALS
PICTURES = (".aseprite", ".ase", ".png")                      # the first that is there wins
SOUNDS = (".wav", ".flac", ".ogg")
CLIP_KEYS = {"frames", "durations", "loop", "events"}

_num = lambda v: isinstance(v, (int, float)) and math.isfinite(v)
_pair = lambda v: isinstance(v, list) and len(v) == 2 and all(map(_num, v))
KEYS = {                                                      # name → what it must be: checked here, or poll() would raise
    "origin": ("[x, y]", _pair), "normal": ('"auto"', lambda v: v == "auto"), "gloss": ("a number", _num),
    "solid": ("a number", _num), "glow_strength": ("a number", _num), "loop": ("true or false", lambda v: isinstance(v, bool)),
    "durations": ("seconds, one number or a list", lambda v: _num(v) or isinstance(v, list) and all(map(_num, v))),
    "events": ("{frame: name}", lambda v: isinstance(v, dict)), "clips": ("{name: clip}", lambda v: isinstance(v, dict)),
    "frame": ("[w, h] in whole pixels", lambda v: _pair(v) and all(isinstance(x, int) for x in v)),
    "count": ("a whole number", lambda v: isinstance(v, int))}
TRIES = 12                                                    # 3 s of looks at a file that stays unreadable


class AssetError(RuntimeError):
    """A file that can't be used; the message has its path and the reason."""


class Picture:
    """One file, ready for a sheet. sprites: [(name, rgba, origin, extras)]; clips: name → Clip; slices: those of Aseprite."""

    def __init__(self, name, files, trim=True):
        o = {k: v for role in ("defaults", "json") if role in files for k, v in _options(files[role]).items()}
        if name == "white":
            raise AssetError('"white" is the sheet\'s own pixel: choose another name')
        ase = files["main"].lower().endswith((".aseprite", ".ase"))
        (self._ase if ase else self._png)(files, o)           # → pics, maps, pivots, secs, tags, slices, notes
        n = len(self.pics)
        self.names = [name] if n == 1 else [f"{name}/{i}" for i in range(n)]
        self.sprites = [self._sprite(i, o, trim) for i in range(n)]
        if n > 1:
            self.sprites.append((name, *self.sprites[0][1:]))
        base = {"frames": range(n), "loop": True}
        self.clips = {name: self._clip(name, base, {k: o[k] for k in ("durations", "loop", "events") if k in o})}
        own = {k: v if isinstance(v, dict) else {"frames": v} for k, v in o.get("clips", {}).items()}
        for tag in [*self.tags, *(k for k in own if k not in self.tags)]:
            if f"{name}/{tag}" in self.names:
                raise AssetError(f"the clip {tag!r} is called like a frame's number")
            self.clips[f"{name}/{tag}"] = self._clip(tag, self.tags.get(tag, {"loop": True}), own.get(tag, {}))
        del self.pics, self.maps

    def _ase(self, files, o):
        a = aseprite.read(files["main"])
        if "frame" in o or "count" in o:
            raise AssetError('"frame" and "count" are for PNGs')
        n = range(len(a.durations))
        self.pics, self.secs, self.slices = [a.image(i) for i in n], a.durations, {s.name: s for s in a.slices}
        self.maps = [{m: x for m in MAPS if (x := a.material(m, i)) is not None} for i in n]
        self.pivots = [a.pivot(i) for i in n]
        self.notes = [[e.strip() for text in a.notes(i) for e in text.split(",") if e.strip()] for i in n]
        self.tags = {}
        for t in a.tags:
            if t.name in self.tags:
                raise AssetError(f"two tags are called {t.name!r}")
            frames, loop = t.frames()
            self.tags[t.name] = {"frames": frames, "loop": loop}

    def _png(self, files, o):
        whole = _load_png(files["main"])
        h, w = whole.shape[:2]
        fw, fh = o.get("frame", (w, h))
        if not (0 < fw <= w and 0 < fh <= h) or w % fw or h % fh:
            raise AssetError(f"{w}×{h} pixels can't be cut into frames of {fw}×{fh}")
        cols = w // fw
        n = o.get("count", cols * (h // fh))
        if not 0 < n <= cols * (h // fh):
            raise AssetError(f'"count" is {n}, but there is room for {cols * (h // fh)} frames')
        cut = lambda a: [a[i // cols * fh:(i // cols + 1) * fh, i % cols * fw:(i % cols + 1) * fw] for i in range(n)]
        self.pics, self.maps = cut(whole), [{} for _ in range(n)]
        for m in MAPS:
            if m in files:
                a = _load_png(files[m])
                if a.shape != whole.shape:
                    raise AssetError(f"{os.path.basename(files[m])} is {a.shape[1]}×{a.shape[0]}, the picture {w}×{h}")
                for d, x in zip(self.maps, cut(a)):
                    d[m] = x
        self.secs, self.pivots, self.notes, self.tags, self.slices = [0.1] * n, [None] * n, [[]] * n, {}, {}

    def _sprite(self, i, o, trim):
        a, maps = self.pics[i], self.maps[i]
        x, y = o.get("origin") or self.pivots[i] or (a.shape[1] / 2, a.shape[0])
        if "glow" in maps:                                    # a flame drawn on the glow layer only must be seen too
            g = maps["glow"]
            bare = (a[..., 3] == 0) & (g[..., 3] > 0)
            if bare.any():
                a, g = a.copy(), g.copy()
                a[bare] = g[bare]
                g[bare, 3] = 255                              # (its opacity is the picture's now)
                maps["glow"] = g
        if trim:                                              # empty borders would cost room in the atlas and time to draw
            ys, xs = np.flatnonzero(a[..., 3].any(1)), np.flatnonzero(a[..., 3].any(0))
            y0, y1, x0, x1 = (ys[0], ys[-1] + 1, xs[0], xs[-1] + 1) if len(ys) else (0, 1, 0, 1)
            a, maps = a[y0:y1, x0:x1], {k: m[y0:y1, x0:x1] for k, m in maps.items()}
            x, y = x - int(x0), y - int(y0)
        extras = {k: o[k] for k in ("normal", "gloss", "solid", "glow_strength") if k in o}
        for k, m in maps.items():
            extras[k] = m if k in ("normal", "glow") else m[..., :3].mean(-1, dtype=F32) * m[..., 3] / F32(255 * 255)
        return self.names[i], a, (x, y), extras

    def _clip(self, what, base, own):
        if unknown := own.keys() - CLIP_KEYS:
            raise AssetError(f"clip {what!r}: unknown {', '.join(sorted(unknown))}; there are {', '.join(sorted(CLIP_KEYS))}")
        _check(own, f"clip {what!r}: ")
        frames = list(own.get("frames", base.get("frames", ())))
        if not frames or not all(isinstance(i, int) and 0 <= i < len(self.names) for i in frames):
            raise AssetError(f"clip {what!r}: frames {frames} of a file that has {len(self.names)}")
        events = own.get("events", {k: self.notes[i] for k, i in enumerate(frames) if self.notes[i]})
        return Clip([self.names[i] for i in frames], own.get("durations", [self.secs[i] for i in frames]),
                    own.get("loop", base["loop"]), events)


def _options(path):
    with open(path, encoding="utf-8-sig") as f:
        o = json.load(f)
    if not isinstance(o, dict) or (unknown := o.keys() - KEYS):
        raise AssetError(f"{os.path.basename(path)}: "
                         + (f"unknown {', '.join(sorted(unknown))}; there are {', '.join(sorted(KEYS))}"
                            if isinstance(o, dict) else "expected {…}"))
    _check(o)
    return o


def _check(o, where=""):
    for k, v in o.items():
        if k in KEYS and not KEYS[k][1](v):
            raise AssetError(f'{where}"{k}" is {json.dumps(v)}, but must be {KEYS[k][0]}')


def _load_png(path):
    from PIL import Image                                     # (here: a game without PNGs needn't wait for it)
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"\x89PNG":
        raise AssetError("not a PNG file")
    if b"IEND\xaeB`\x82" not in data:                        # its last bytes (PIL takes some files that aren't all there yet)
        raise AssetError("the file ends too early")
    with Image.open(io.BytesIO(data)) as im:
        return np.array(im.convert("RGBA"))


# ── sounds ──
def load_sound(path):
    """A sound file as kor.sound.Sound."""
    from .music.core import SR
    from .sound import Sound
    if str(path).lower().endswith(".wav"):
        with open(path, "rb") as f:
            a, sr = read_wav(f.read())
    else:
        try:
            import soundfile
        except ImportError:
            raise AssetError("this format needs the package soundfile (uv add soundfile); .wav works without") from None
        a, sr = soundfile.read(str(path), dtype="float32", always_2d=True)
    return Sound(resample(a[:, :2] if a.shape[1] > 1 else a[:, 0], sr, SR))


def read_wav(data):
    """The bytes of a .wav → (float32 (n, channels), −1 … 1, sample rate). Our own reader: Python's knows no float samples and
    takes a half-saved file for a short one."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AssetError("not a WAV file")
    at, fmt = 12, None
    while at + 8 <= len(data):
        kind, size = data[at:at + 4], struct.unpack_from("<I", data, at + 4)[0]
        body, at = data[at + 8:at + 8 + size], at + 8 + size + size % 2
        if kind == b"data" and size == 0xFFFFFFFF:            # written by a program that didn't know the length yet
            size = len(body)
        if len(body) < size:
            break
        if kind == b"fmt ":
            fmt, ch, sr, _, align, bits = struct.unpack_from("<HHIIHH", body)
            if fmt == 0xFFFE:                                 # "extensible": the real format is in its id
                fmt = struct.unpack_from("<H", body, 24)[0]
            if (fmt, bits) not in ((1, 8), (1, 16), (1, 24), (1, 32), (3, 32), (3, 64)) or not ch or not sr:
                raise AssetError(f"format {fmt} with {bits} bits isn't supported: save it as PCM or float")
        elif kind == b"data" and fmt:
            n = len(body) // (ch * bits // 8)
            if not n:                                         # (many programs write the length last, so it isn't finished)
                raise AssetError("there are no samples in it")
            body = body[:n * ch * bits // 8]
            if fmt == 3:
                a = np.frombuffer(body, f"<f{bits // 8}").astype(F32)
            elif bits == 8:
                a = (np.frombuffer(body, np.uint8).astype(F32) - 128) / 128
            elif bits == 24:
                b = np.frombuffer(body, np.uint8).reshape(-1, 3)
                lo, mid, hi = b[:, 0].astype(np.int32), b[:, 1].astype(np.int32), b[:, 2].view(np.int8).astype(np.int32)
                a = (lo | mid << 8 | hi << 16) / F32(1 << 23)
            else:
                a = (np.frombuffer(body, f"<i{bits // 8}") / 2.0 ** (bits - 1)).astype(F32)
            return a.reshape(n, ch), sr
    raise AssetError("the file ends too early")


def resample(a, sr, to):
    """Along axis 0, by its spectrum: nothing above half the new rate stays to alias."""
    if sr == to or not len(a):
        return a.astype(F32)
    g = math.gcd(sr, to)
    n = -(-(len(a) + 64) // (sr // g)) * (sr // g)            # with some silence, as the end runs into the beginning
    m = n // (sr // g) * (to // g)
    f = np.fft.rfft(a, n, axis=0)                             # (irfft leaves out what m has no room for)
    return (np.fft.irfft(f, m, axis=0) * (m / n))[:math.ceil(len(a) * to / sr)].astype(F32)


# ── the folder ──
class Assets:
    """trim: cut the empty borders off pictures (their origin stays where it was)."""

    def __init__(self, folder, draw=None, trim=True, every=0.25):
        self.folder, self.draw, self.trim, self.every = os.fspath(folder), draw, trim, every
        self.clips: dict[str, Clip] = {}
        self.sounds = {}
        self.pictures: dict[str, Picture] = {}
        self.errors: dict[str, str] = {}                      # path → why the last save of it isn't used
        self._sheets, self._callbacks = [], []                # (weakly: a sheet the game drops isn't built any more)
        self._owner = {}                                      # sprite or clip → the file it is from
        self._seen, self._bad = {}, {}                        # what was read already, and what couldn't be: key → signature …
        self._disk = None                                     # the last look at the folder
        self._news, self._lock = [], threading.Lock()
        self._thread, self._stop, self._reading = None, threading.Event(), False
        if not os.path.isdir(self.folder):
            raise AssetError(f"no folder {self.folder}")
        for (kind, name), files, sig in self._changed():
            self._adopt(kind, name, self._read(kind, name, files))
            self._seen[kind, name] = sig

    # ── for the game ──
    def sheet(self, dev=None):
        """A new Sheet, built: the sprites of draw(sheet) and those of the files. poll() keeps it up to date."""
        from .sprites import Sheet
        s = Sheet()
        if self.draw:
            self.draw(s)
        return self.fill(s).build(dev)

    def fill(self, sheet):
        """Puts all pictures into a sheet of yours (build() it afterwards) and keeps it up to date from then on."""
        for p in self.pictures.values():
            self._put(sheet, p)
        if not any(s is sheet for s in self._alive()):
            self._sheets.append(weakref.ref(sheet))
        return sheet

    def on_reload(self, callback):
        """callback(names of the files that changed), after everything is in place."""
        self._callbacks.append(callback)

    def poll(self, now=False):
        """Takes over what was saved since the last call; returns the names. Call it between frames, from the thread that draws.
        now: look at the folder here and at once, instead of in the background."""
        if now:
            self._look()
        elif self._thread is None and not self._stop.is_set():
            self._thread = threading.Thread(target=_watch, args=(weakref.ref(self), self.every, self._stop), daemon=True)
            self._thread.start()
        if self._reading and not now:                         # half a millisecond for the thread: beside a game that never
            time.sleep(0.0005)                                # waits it hardly gets the GIL, and the reload would take seconds
        if not self._news or not self._lock.acquire(blocking=now):   # still reading: no frame waits for the end of that
            return []
        news, self._news = self._news, []
        self._lock.release()
        pictures, sheets = False, self._alive()
        for kind, name, new in news:
            self._adopt(kind, name, new)
            if kind == "picture":
                pictures = True
                for s in sheets:
                    self._put(s, new)
        for s in sheets if pictures else ():
            if s.atlas is not None:
                s.build(s.atlas.device)
        done = list(dict.fromkeys(name for _, name, _ in news))   # (saved twice since the last call: named once)
        if done:
            for f in self._callbacks:
                f(done)
        return done

    def close(self):
        """Ends the watching."""
        self._stop.set()

    # ── inside ──
    def _alive(self):
        self._sheets = [r for r in self._sheets if r() is not None]
        return [s for r in self._sheets if (s := r()) is not None]

    @staticmethod
    def _put(sheet, p):
        for name, rgba, origin, extras in p.sprites:
            sheet.replace(name, rgba, origin, **extras)
        for name, c in p.clips.items():
            sheet.anims[name] = sheet.anim_names[name] = list(c.frames)

    def _adopt(self, kind, name, new):
        if kind == "sound":
            if name in self.sounds:
                self.sounds[name].data = new.data             # in place: the game may hold the Sound
            else:
                self.sounds[name] = new
            return
        for c, clip in new.clips.items():
            if c in self.clips:
                self.clips[c].become(clip)
            else:
                self.clips[c] = clip
        self.pictures.pop(name, None)                         # (to the end: a later sheet() must see it win over deleted files)
        self.pictures[name] = new

    def _read(self, kind, name, files):
        try:
            if kind == "sound":
                return load_sound(files["main"])
            new = Picture(name, files, self.trim)
            names = {*new.clips, *(s[0] for s in new.sprites)}
            for c in sorted(names):
                other = self._owner.get(c, name)
                if other != name and ("picture", other) in self._seen:   # (else that file was deleted since)
                    raise AssetError(f"{other!r} and {name!r} both make {c!r}")
        except Exception as e:                                # (PIL alone has half a dozen kinds for a damaged file)
            raise AssetError(f"{files['main']}: {e or type(e).__name__}") from e
        self._owner = {c: o for c, o in self._owner.items() if o != name} | dict.fromkeys(names, name)
        return new

    def _changed(self):
        """[((kind, name), files by role, signature)] of what is on disk and not as we read it."""
        disk = [*_walk(self.folder)]
        if disk == self._disk and not self._bad:              # as a rule. The thread mustn't hold the GIL for long
            return []
        self._disk, found, defaults = disk, {}, {}
        for rel, path, stamp in disk:
            stem, ext = os.path.splitext(rel)
            ext = ext.lower()
            if ext in SOUNDS:
                found.setdefault(("sound", stem), {})[ext] = path, stamp
            elif ext == ".json" and stem.rpartition("/")[2] == "defaults":
                defaults[stem.rpartition("/")[0]] = path, stamp
            elif ext == ".json":
                found.setdefault(("picture", stem), {})["json"] = path, stamp
            elif ext in PICTURES:
                base, role = os.path.splitext(stem)
                if ext == ".png" and role[1:].lower() in MAPS:
                    found.setdefault(("picture", base), {})[role[1:].lower()] = path, stamp
                else:
                    found.setdefault(("picture", stem), {})[ext] = path, stamp
        out, there = [], set()
        for key, files in sorted(found.items()):
            kinds = PICTURES if key[0] == "picture" else SOUNDS
            main = next((e for e in kinds if e in files), None)
            if main is None:                                  # a .json or a map without a picture
                continue
            files = {"main" if r == main else r: f for r, f in files.items() if r == main or r not in kinds}
            at = key[1]
            while key[0] == "picture" and at and "defaults" not in files:
                at = at.rpartition("/")[0]
                if at in defaults:
                    files["defaults"] = defaults[at]
            sig = tuple(sorted((r, *f) for r, f in files.items()))
            there.add(key)
            if self._seen.get(key) != sig:
                out.append((key, {r: f[0] for r, f in files.items()}, sig))
        for key in self._seen.keys() - there:                 # deleted: when it comes back, it is new
            del self._seen[key]
            self._hope()
        return out

    def _hope(self):
        """Another file has changed: those that failed may work now (their name was taken, say)."""
        self._bad = {k: (sig, 0, path) for k, (sig, _, path) in self._bad.items()}

    def _look(self):
        """Reads what changed into _news. In the watching thread, so: no Warp, and nothing the game uses."""
        with self._lock:
            changed = self._changed()
            for key in self._bad.keys() - {key for key, *_ in changed}:   # it is gone, or again as we know it
                self._complain(self._bad.pop(key)[2], None)
            for key, files, sig in changed:
                was, tries, _ = self._bad.get(key, (None, 0, 0))
                if was == sig and tries >= TRIES:
                    continue                                  # it won't get better by itself
                self._reading = True
                try:
                    new = self._read(*key, files)
                except AssetError as e:
                    self._bad[key] = sig, tries + 1 if was == sig else 1, files["main"]
                    self._complain(files["main"], e)
                    continue
                self._bad.pop(key, None)
                self._complain(files["main"], None)
                self._seen[key] = sig
                self._news.append((*key, new))
                self._hope()
            self._reading = False

    def _complain(self, path, e):
        """Notes an error (None: it is well again). Always a new dict: the game may be going through the old one."""
        if e is None:
            if path in self.errors:
                self.errors = {k: v for k, v in self.errors.items() if k != path}
        elif self.errors.get(path) != str(e):
            self.errors = {**self.errors, path: str(e)}
            print(f"kor: not reloaded: {e}", file=sys.stderr)


def _walk(folder, prefix=""):
    """(path below the folder with /, path, (time, size)) of every file. scandir gets both numbers with the directory, so a
    look costs no call per file on Windows."""
    try:
        with os.scandir(folder) as it:
            for e in it:
                if e.name.startswith("."):
                    continue
                if e.is_dir():
                    yield from _walk(e.path, f"{prefix}{e.name}/")
                else:
                    s = e.stat()
                    yield prefix + e.name, e.path, (s.st_mtime_ns, s.st_size)
    except OSError:                                           # deleted while we look: the next look will tell
        return


def _watch(ref, every, stop):
    while not stop.wait(every):
        a = ref()
        if a is None:                                         # nobody holds the Assets any more
            return
        a._look()
        del a
