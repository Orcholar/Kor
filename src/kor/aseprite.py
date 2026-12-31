"""Reads Aseprite's own files (.aseprite, .ase), so drawings need no export step: what is saved is what the game shows.

    a = read("hero.aseprite")           # or bytes; AseError with a plain reason when the file is damaged
    a.image(3)                          # frame 3 as (h, w, 4) uint8, as Aseprite shows it
    a.material("glow", 3)               # the layer (or group) called "glow" by itself, or None
    a.tags, a.durations, a.pivot(3)     # what kor.assets makes clips and origins of

Layers called normal, glow, gloss or solid (any case) are material maps: they never show in image(), and their own eye icon
doesn't matter, so an artist can hide them while drawing.

Read: RGBA, grayscale and indexed; layers, groups, opacity, all cel types (linked, compressed, tilemaps with flips), z-index,
tags with direction and repeat, slices with pivots, palettes, text and colour of user data. Not read: colour profiles
(files are taken as sRGB), typed user-data properties, tilesets kept in another file (an AseError).
All blend modes; one that a later Aseprite may add is shown as normal (`a.approximated` names those layers).

write() makes simple files, for tests and for handing code-drawn sprites to an artist.
Format: https://github.com/aseprite/aseprite/blob/main/docs/ase-file-specs.md"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
import os
import struct
import zlib

import numpy as np

F32 = np.float32
MATERIALS = ("normal", "glow", "gloss", "solid")
DIRECTIONS = ("forward", "reverse", "pingpong", "pingpong_reverse")
MAX_SIDE = 8192                                               # a bigger canvas is a damaged header, not a sprite
NORMAL, GROUP, TILEMAP = 0, 1, 2


class AseError(ValueError):
    """The file can't be read; the message says why."""


@dataclass
class Layer:
    name: str
    kind: int = NORMAL
    level: int = 0                                            # depth in the groups
    visible: bool = True
    background: bool = False
    reference: bool = False
    blend: int = 0
    opacity: float = 1.0
    tileset: int = -1
    parent: int = -1                                          # the group it is in (index), −1: none
    text: str = ""                                            # user data
    color: tuple | None = None


@dataclass
class Cel:
    x: int
    y: int
    opacity: float
    z: int
    rgba: np.ndarray | None                                   # (h, w, 4) uint8
    link: int = -1
    text: str = ""
    color: tuple | None = None

    @cached_property
    def hard(self):
        """Every pixel is opaque or not there at all."""
        a = self.rgba[..., 3]
        return bool(((a == 0) | (a == 255)).all())


@dataclass
class Tag:
    name: str
    first: int
    last: int
    direction: str = "forward"                                # one of DIRECTIONS
    repeat: int = 0                                           # 0: for ever; n: n sweeps (ping-pong: there, back, there …)
    text: str = ""
    color: tuple | None = None

    def frames(self, limit=4096):
        """(frame numbers of one pass, whether it loops). A finite tag comes with its repeats written out."""
        f = list(range(self.first, self.last + 1))
        if self.direction in ("reverse", "pingpong_reverse"):
            f.reverse()
        if not self.direction.startswith("pingpong"):
            return (f * self.repeat, False) if 0 < self.repeat * len(f) <= limit else (f, True)
        if 0 < self.repeat * len(f) <= limit:
            out = list(f)
            for k in range(1, self.repeat):                   # the turning frames show once, not twice
                out += (f[::-1] if k % 2 else f)[1:]
            return out, False
        return f + f[-2:0:-1], True


@dataclass
class Slice:
    name: str
    keys: list = field(default_factory=list)                  # (from frame, x, y, w, h, pivot (x, y) on the canvas or None)
    text: str = ""
    color: tuple | None = None

    def at(self, frame):
        """The key valid at a frame, or None before the first."""
        now = [k for k in self.keys if k[0] <= frame]
        return max(now, key=lambda k: k[0]) if now else None


@dataclass
class _Tileset:
    tiles: np.ndarray | None                                  # (n, h, w) + pixel
    name: str
    text: str = ""
    color: tuple | None = None


class _Bytes:
    """A cursor that says so when the data ends early."""

    def __init__(self, data, what="file"):
        self.data, self.at, self.what = data, 0, what

    def take(self, n):
        b = self.data[self.at:self.at + n]
        if n < 0 or len(b) < n:
            raise AseError(f"the {self.what} ends too early")
        self.at += n
        return b

    def get(self, fmt):
        v = struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))
        return v[0] if len(v) == 1 else v

    def text(self):
        return bytes(self.take(self.get("H"))).decode("utf-8", "replace")

    def rest(self):
        return self.take(len(self.data) - self.at)


def _inflate(data, size):
    """Exactly `size` bytes, never more: a damaged file mustn't fill the memory."""
    try:
        out = zlib.decompressobj().decompress(data, size) if size else b""
    except zlib.error as e:
        raise AseError(f"damaged picture data ({e})") from None
    if len(out) < size:
        raise AseError("picture data ends too early")
    return out


class Aseprite:
    """One file, read. Frames are numbered from 0."""

    def __init__(self, data: bytes):
        r = _Bytes(memoryview(data))
        if len(data) < 128:
            raise AseError("not an Aseprite file (too short)")
        size, magic, frames, self.w, self.h, self.depth, flags = r.get("IHHHHHI")
        if magic != 0xA5E0:
            raise AseError("not an Aseprite file")
        if size > len(data):
            raise AseError(f"incomplete: {len(data)} of {size} bytes")   # half saved
        if self.depth not in (8, 16, 32):
            raise AseError(f"unknown colour depth {self.depth}")
        if not (0 < self.w <= MAX_SIDE and 0 < self.h <= MAX_SIDE) or not frames:
            raise AseError(f"impossible size: {self.w}×{self.h}, {frames} frames")
        speed, _, _, self.transparent = r.get("HIIB")
        self._layer_opacity, self._groups_blend, self._uuids = bool(flags & 1), bool(flags & 2), bool(flags & 4)
        r.at = 128
        self.durations: list[float] = []                      # seconds
        self.layers: list[Layer] = []
        self.cels: list[dict[int, Cel]] = []                  # per frame: layer index → cel
        self.tags: list[Tag] = []
        self.slices: list[Slice] = []
        self.tilesets: dict[int, _Tileset] = {}
        self.palette = np.zeros((256, 4), np.uint8)
        self.palette[:, 3] = 255
        self.text, self.color = "", None                      # the sprite's own user data
        self._new_palette = False
        self._raw = []                                        # indexed pixels wait for the palette to be complete
        for f in range(frames):
            start = r.at
            n_bytes, magic, old, ms, _, new = r.get("IHHHHI")
            if magic != 0xF1FA:
                raise AseError(f"frame {f} is damaged")
            self.durations.append((ms or speed or 100) / 1000)
            self.cels.append({})
            self._target, self._queue = self if f == 0 else None, []   # what a user-data chunk belongs to
            for _ in range(new or old):
                size, kind = r.get("IH")
                if size < 6:
                    raise AseError(f"frame {f} is damaged")
                self._chunk(f, kind, _Bytes(r.take(size - 6), f"data of frame {f}"))
            r.at = start + n_bytes if n_bytes >= 16 else r.at
        self._finish()

    # ── chunks ──
    def _chunk(self, f, kind, c):
        if kind != 0x2020:
            self._queue = []
        if kind == 0x2004:
            self._layer(c)
        elif kind == 0x2005:
            self._cel(f, c)
        elif kind == 0x2018:
            n, _ = c.get("H8s")
            fresh = []
            for _ in range(n):
                a, b, way, repeat, _ = c.get("HHBH10s")
                fresh.append(Tag(c.text(), a, b, DIRECTIONS[way] if way < 4 else "forward", repeat))
            self.tags += fresh
            self._target, self._queue = None, fresh           # its user data follows, one chunk per tag
        elif kind == 0x2019:
            _, first, last, _ = c.get("III8s")
            self._new_palette, self._target = True, self
            for i in range(first, last + 1):
                named, *rgba = c.get("H4B")
                if i < 256:
                    self.palette[i] = rgba
                if named & 1:
                    c.text()
        elif kind in (0x0004, 0x0011) and not self._new_palette:
            i = 0
            for _ in range(c.get("H")):
                skip, n = c.get("BB")
                i += skip
                for _ in range(n or 256):
                    rgb = np.array(c.get("3B"), int)
                    if i < 256:
                        self.palette[i, :3] = rgb if kind == 4 else rgb * 255 // 63
                    i += 1
        elif kind == 0x2020:
            flags = c.get("I")
            text = c.text() if flags & 1 else ""
            color = c.get("4B") if flags & 2 else None
            to = self._queue.pop(0) if self._queue else self._target
            if to is not None:
                to.text, to.color = text, color
            if isinstance(to, _Tileset):
                self._target = None                           # those that follow belong to its tiles
        elif kind == 0x2022:
            self._slice(c)
        elif kind == 0x2023:
            self._tileset(c)
        # else: colour profile, cel extra, external files, masks: nothing a game needs

    def _layer(self, c):
        flags, kind, level, _, _, blend, opacity, _ = c.get("HHHHHHB3s")
        lay = Layer(c.text(), kind, level, bool(flags & 1), bool(flags & 8), bool(flags & 64), blend,
                    opacity / 255 if self._layer_opacity else 1.0)
        if kind == GROUP and not self._groups_blend:
            lay.blend, lay.opacity = 0, 1.0                   # older files hold junk there
        if kind == TILEMAP:
            lay.tileset = c.get("I")
        for i in range(len(self.layers) - 1, -1, -1):
            if self.layers[i].kind == GROUP and self.layers[i].level < level:
                lay.parent = i
                break
        self.layers.append(lay)
        self._target = lay

    def _cel(self, f, c):
        layer, x, y, opacity, kind, z, _ = c.get("HhhBHh5s")
        if layer >= len(self.layers):
            raise AseError(f"frame {f} has a cel on a layer that doesn't exist")
        cel = Cel(x, y, opacity / 255, z, None)
        if kind == 1:
            cel.link = c.get("H")
            if cel.link >= f or layer not in self.cels[cel.link]:
                raise AseError(f"frame {f} is linked to a cel that doesn't exist")
        elif kind in (0, 2):
            w, h = c.get("HH")
            if w * h > MAX_SIDE * MAX_SIDE:
                raise AseError(f"frame {f}: impossible size of a cel")
            size = w * h * self.depth // 8
            data = c.take(size) if kind == 0 else _inflate(c.rest(), size)
            self._raw.append((cel, self._pixels(data, (h, w)), self.layers[layer].background))
        elif kind == 3:
            w, h, bits, m_id, m_x, m_y, m_d, _ = c.get("HHHIIII10s")
            if bits != 32:
                raise AseError(f"frame {f}: tilemap with {bits} bits per tile")
            if w * h > MAX_SIDE * MAX_SIDE:
                raise AseError(f"frame {f}: impossible size of a tilemap")
            grid = np.frombuffer(_inflate(c.rest(), w * h * 4), "<u4").reshape(h, w)
            self._raw.append((cel, self._tilemap(grid, self.layers[layer], m_id, m_x, m_y, m_d), False))
        else:
            raise AseError(f"frame {f}: unknown kind of cel ({kind})")
        self.cels[f][layer] = cel
        self._target = cel

    def _pixels(self, data, shape):
        a = np.frombuffer(data, np.uint8)
        return a.reshape(shape) if self.depth == 8 else a.reshape(*shape, self.depth // 8)

    def _tileset(self, c):
        ident, flags, n, tw, th, _, _ = c.get("IIIHHh14s")
        ts = self.tilesets[ident] = _Tileset(None, c.text())
        if flags & 1:
            c.get("II")
        if flags & 2:
            size = c.get("I")
            if tw * th * n > MAX_SIDE * MAX_SIDE:
                raise AseError("a tileset is damaged")
            ts.tiles = self._pixels(_inflate(c.take(size), tw * th * n * self.depth // 8), (n, th, tw))
        self._target = ts

    def _tilemap(self, grid, layer, m_id, m_x, m_y, m_d):
        ts = self.tilesets.get(layer.tileset)
        if ts is None or ts.tiles is None:
            raise AseError(f"layer {layer.name!r} uses a tileset kept in another file: embed it")
        ids, (n, th, tw) = grid & m_id, ts.tiles.shape[:3]
        if grid.size and ids.max() >= n:
            raise AseError(f"layer {layer.name!r} uses a tile that doesn't exist")
        if grid.size * th * tw > MAX_SIDE * MAX_SIDE:
            raise AseError(f"layer {layer.name!r}: impossible size")
        t = ts.tiles[ids]                                     # (rows, cols, th, tw, …)
        # the diagonal flip comes first, then left-right and top-down
        for mask, flipped in ((m_d, lambda a: a.swapaxes(1, 2)), (m_x, lambda a: a[:, :, ::-1]), (m_y, lambda a: a[:, ::-1])):
            on = (grid & mask) != 0
            if on.any():
                if mask == m_d and th != tw:
                    raise AseError(f"layer {layer.name!r}: diagonal flips need square tiles")
                t[on] = flipped(t[on]).copy()
        t = t.swapaxes(1, 2)
        return t.reshape(grid.shape[0] * th, grid.shape[1] * tw, *ts.tiles.shape[3:])

    def _slice(self, c):
        n, flags, _ = c.get("III")
        s = Slice(c.text())
        for _ in range(n):
            frame, x, y, w, h = c.get("IiiII")
            if flags & 1:
                c.get("iiII")                                 # nine-patch centre
            pivot = c.get("ii") if flags & 2 else None
            s.keys.append((frame, x, y, w, h, (x + pivot[0], y + pivot[1]) if pivot else None))
        self.slices.append(s)
        self._target = s

    def _finish(self):
        for cel, a, background in self._raw:
            if self.depth == 32:
                cel.rgba = a
            elif self.depth == 16:
                cel.rgba = a[..., (0, 0, 0, 1)]
            else:
                cel.rgba = self.palette[a]
                if not background:                            # on a background layer that index is a colour like the others
                    cel.rgba[a == self.transparent] = 0
        del self._raw
        for cels in self.cels:                                # links point back, so in order each target is resolved already
            for i, cel in cels.items():
                if cel.link >= 0:
                    src = self.cels[cel.link][i]
                    cel.rgba, cel.x, cel.y, cel.opacity = src.rgba, src.x, src.y, src.opacity
        last = len(self.durations) - 1
        for t in self.tags:
            if t.first > t.last or t.first > last:
                raise AseError(f"tag {t.name!r} covers frames that don't exist")
            t.last = min(t.last, last)
        self.approximated = [la.name for la in self.layers if la.blend not in _BLEND and la.blend != 0]
        self._kids: dict[int, list[int]] = {}
        for i, la in enumerate(self.layers):
            self._kids.setdefault(la.parent, []).append(i)

    # ── pictures ──
    def image(self, frame):
        """(h, w, 4) uint8, straight alpha: the visible layers without the material maps."""
        return self._render(frame, self._kids.get(-1, ()), False)

    def material(self, name, frame):
        """The map drawn on the layers or groups of that name, as (h, w, 4) uint8; None if there is no such layer."""
        same = [la.name.strip().lower() == name for la in self.layers]
        roots = [i for i, la in enumerate(self.layers) if same[i] and not (la.parent >= 0 and same[la.parent])]
        return self._render(frame, roots, True) if roots else None

    def _render(self, frame, roots, material):
        order = self._order(frame, roots, material)
        if all(isinstance(c, Cel) and la.blend == 0 and la.opacity * c.opacity == 1 and c.hard for la, c in order):
            out = np.zeros((self.h, self.w, 4), np.uint8)     # nearly all pixel art: nothing to blend, ten times as fast
            for _, c in order:
                if at := self._place(c.x, c.y, c.rgba):
                    to, a = out[at[0]], c.rgba[at[1]]
                    np.copyto(to, a, where=a[..., 3:] > 0)
            return out
        out = np.zeros((self.h, self.w, 4), F32)
        self._compose(out, frame, order, material)
        return (out * 255 + 0.5).astype(np.uint8)

    def _place(self, x, y, a):
        """Where a picture at (x, y) lies on the canvas, and which part of it does; None: it lies outside."""
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + a.shape[1], self.w), min(y + a.shape[0], self.h)
        return (np.s_[y0:y1, x0:x1], np.s_[y0 - y:y1 - y, x0 - x:x1 - x]) if x0 < x1 and y0 < y1 else None

    def _order(self, frame, ids, material):
        """[(layer, its cel, or its number for a group that is drawn by itself first)] from the back to the front."""
        order = []

        def collect(i, forced):
            la = self.layers[i]
            if la.reference or not (forced or la.visible) or (not material and la.name.strip().lower() in MATERIALS):
                return
            if la.kind != GROUP:
                cel = self.cels[frame].get(i)
                if cel is not None:
                    order.append((i + cel.z, cel.z, la, cel))
            elif la.blend or la.opacity < 1:
                order.append((i, 0, la, i))                   # drawn by itself, then laid on as one picture
            else:
                for k in self._kids.get(i, ()):
                    collect(k, False)

        for i in ids:
            collect(i, material)
        return [o[2:] for o in sorted(order, key=lambda o: o[:2])]

    def _compose(self, out, frame, order, material):
        for la, what in order:
            if isinstance(what, Cel):
                x, y, a = what.x, what.y, what.rgba.astype(F32) / 255
                opacity = la.opacity * what.opacity
            else:
                x, y, a, opacity = 0, 0, np.zeros_like(out), la.opacity
                self._compose(a, frame, self._order(frame, self._kids.get(what, ()), material), material)
            if at := self._place(x, y, a):
                lay(out[at[0]], a[at[1]], opacity, la.blend)

    def pivot(self, frame):
        """The origin at a frame, in canvas pixels, or None: the pivot of the slice called "pivot" or "origin", else of the
        first slice that has one."""
        at = [(s.name.strip().lower() not in ("pivot", "origin"), i, k[5]) for i, s in enumerate(self.slices)
              if (k := s.at(frame)) is not None and k[5] is not None]
        return min(at)[2] if at else None

    def notes(self, frame):
        """The user-data texts of a frame's cels (kor.assets reads events from them)."""
        return [c.text for _, c in sorted(self.cels[frame].items()) if c.text]


# ── blending: colours 0 … 1; b below, s on top ──
def _hard(b, s):
    return np.where(s < 0.5, 2 * b * s, 1 - 2 * (1 - b) * (1 - s))


def _soft(b, s):
    d = np.where(b <= 0.25, ((16 * b - 12) * b + 4) * b, np.sqrt(b))
    return np.where(s <= 0.5, b - (1 - 2 * s) * b * (1 - b), b + (2 * s - 1) * (d - b))


def _light(c):
    return c @ np.array([0.3, 0.59, 0.11], F32)[:, None]


def _sat(c):
    return c.max(-1, keepdims=True) - c.min(-1, keepdims=True)


def _with_light(c, li):
    c = c + (li - _light(c))
    lo, hi = c.min(-1, keepdims=True), c.max(-1, keepdims=True)
    c = np.where(lo < 0, li + (c - li) * li / np.maximum(li - lo, 1e-6), c)
    return np.where(hi > 1, li + (c - li) * (1 - li) / np.maximum(hi - li, 1e-6), c)


def _with_sat(c, sat):
    return (c - c.min(-1, keepdims=True)) * sat / np.maximum(_sat(c), 1e-6)


def _over(a, b):
    """a / b, with 0 / 0 = 0 and n / 0 = 1."""
    return np.where(a <= 0, 0, np.minimum(1, a / np.maximum(b, 1e-6)))


_BLEND = {1: lambda b, s: b * s, 2: lambda b, s: b + s - b * s, 3: lambda b, s: _hard(s, b), 4: np.minimum, 5: np.maximum,
          6: lambda b, s: _over(b, 1 - s), 7: lambda b, s: 1 - _over(1 - b, s), 8: _hard, 9: _soft,
          10: lambda b, s: np.abs(b - s), 11: lambda b, s: b + s - 2 * b * s,
          12: lambda b, s: _with_light(_with_sat(s, _sat(b)), _light(b)),
          13: lambda b, s: _with_light(_with_sat(b, _sat(s)), _light(b)),
          14: lambda b, s: _with_light(s, _light(b)), 15: lambda b, s: _with_light(b, _light(s)),
          16: lambda b, s: np.minimum(1, b + s),
          17: lambda b, s: np.maximum(0, b - s), 18: _over}


def lay(under, over, opacity=1.0, blend=0):
    """Lays straight-alpha picture `over` on `under` (float 0 … 1, same size), in place."""
    sa, ba, bc, sc = over[..., 3:] * F32(opacity), under[..., 3:], under[..., :3], over[..., :3]
    if blend in _BLEND:
        k = 1 - (1 - ba) * (1 - ba * sa)                      # only where there is something to blend with, as Aseprite does
        sc = sc + (_BLEND[blend](bc, sc) - sc) * k
    ra = sa + ba - sa * ba
    under[..., :3] = np.where(ra > 0, bc + (sc - bc) * (sa / np.maximum(ra, 1e-9)), 0)
    under[..., 3:] = ra


def read(source) -> Aseprite:
    """source: a path or the file's bytes."""
    data = source if isinstance(source, (bytes, bytearray, memoryview)) else _slurp(source)
    try:
        return Aseprite(bytes(data))
    except (struct.error, IndexError, OverflowError, MemoryError) as e:   # nonsense that no check above caught
        raise AseError(f"damaged file ({e})") from None


def _slurp(path):
    with open(os.fspath(path), "rb") as f:
        return f.read()


# ── writing ──
def write(path, size, layers, cels, durations=(100,), tags=(), slices=(), palette=None, depth=32, tilesets=(), flags=None,
          compress=True):
    """Makes an .aseprite file; returns its bytes (path None: only that).

    layers: names, or dicts (name, kind, level, visible, background, reference, blend, opacity 0–255, tileset, text)
    cels: dicts (frame, layer, x, y, opacity, z, text) with `pixels`: (h, w, 4) uint8; (h, w, 2) or (h, w) at depth 16 or 8;
    or `link`: a frame; or `tiles`: (rows, cols) uint32 of tile | flips (x 1<<31, y 1<<30, diagonal 1<<29)
    durations: ms per frame.  tags: dicts (name, first, last, direction, repeat, text).  tilesets: (n, h, w[, channels]) uint8
    slices: dicts (name, keys = [(frame, x, y, w, h, pivot on the canvas or None)]).  palette: (n, 4) uint8"""
    pack, frames = struct.pack, [[] for _ in durations]
    zip_ = zlib.compress

    def text(s):
        b = s.encode()
        return pack("<H", len(b)) + b

    def put(f, kind, *parts):
        b = b"".join(parts)
        frames[f].append(pack("<IH", len(b) + 6, kind) + b)

    def note(f, d):
        if d.get("text"):
            put(f, 0x2020, pack("<I", 1), text(d["text"]))

    if palette is not None:
        put(0, 0x2019, pack("<III8x", len(palette), 0, len(palette) - 1), *(pack("<H4B", 0, *map(int, c)) for c in palette))
    for i, a in enumerate(tilesets):
        z = zip_(np.ascontiguousarray(a).tobytes())
        put(0, 0x2023, pack("<IIIHHh14x", i, 2 | 4, len(a), a.shape[2], a.shape[1], 1), text(f"tiles{i}"), pack("<I", len(z)), z)
    for d in layers:
        d = {"name": d} if isinstance(d, str) else d
        bits = d.get("visible", True) | 2 | d.get("background", False) << 3 | d.get("reference", False) << 6
        kind = d.get("kind", NORMAL)
        put(0, 0x2004, pack("<HHHHHHB3x", bits, kind, d.get("level", 0), 0, 0, d.get("blend", 0), d.get("opacity", 255)),
            text(d["name"]), pack("<I", d.get("tileset", 0)) if kind == TILEMAP else b"")
        note(0, d)
    if tags:
        put(0, 0x2018, pack("<H8x", len(tags)),
            *(pack("<HHBH10x", t["first"], t["last"], DIRECTIONS.index(t.get("direction", "forward")), t.get("repeat", 0))
              + text(t["name"]) for t in tags))
        for t in tags:
            put(0, 0x2020, pack("<I", 1), text(t.get("text", "")))
    for d in cels:
        a = d.get("pixels", d.get("tiles"))
        kind = 1 if "link" in d else 3 if "tiles" in d else 2 if compress else 0
        head = pack("<HhhBHh5x", d.get("layer", 0), d.get("x", 0), d.get("y", 0), d.get("opacity", 255), kind, d.get("z", 0))
        if kind == 1:
            body = pack("<H", d["link"])
        else:
            body = pack("<HH", a.shape[1], a.shape[0])
            if kind == 3:
                body += pack("<HIIII10x", 32, 0x1FFFFFFF, 1 << 31, 1 << 30, 1 << 29)
            raw = np.ascontiguousarray(a, "<u4" if kind == 3 else np.uint8).tobytes()
            body += zip_(raw) if kind != 0 else raw
        put(d.get("frame", 0), 0x2005, head, body)
        note(d.get("frame", 0), d)
    for s in slices:
        has = any(k[5] is not None for k in s["keys"])
        put(0, 0x2022, pack("<III", len(s["keys"]), 2 * has, 0), text(s["name"]),
            *(pack("<IiiII", *k[:5]) + (pack("<ii", k[5][0] - k[1], k[5][1] - k[2]) if has else b"") for k in s["keys"]))
    body = b"".join(pack("<IHHH2xI", 16 + sum(map(len, c)), 0xF1FA, min(len(c), 0xFFFF), ms, len(c)) + b"".join(c)
                    for c, ms in zip(frames, durations))
    flags = 1 if flags is None else flags
    data = pack("<IHHHHHIHIIB3xH", 128 + len(body), 0xA5E0, len(frames), *size, depth, flags, 100, 0, 0, 0,
                len(palette) if palette is not None else 0).ljust(128, b"\0") + body
    if path is not None:
        with open(os.fspath(path), "wb") as f:
            f.write(data)
    return data
