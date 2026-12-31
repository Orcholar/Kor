"""Shaders of one function per pixel, and kernels that change while the game runs. kor's shaders are Warp kernels in Python;
this only takes the frame around them away.

    # skies.py                                         p: world position of the pixel, y down;  uv: 0 … 1 over the canvas
    @wp.struct
    class Sky:
        low: wp.vec3
        wind: WindState                              # structs may hold others

    @surface
    def dusk(p: wp.vec2, uv: wp.vec2, t: float, q: Sky) -> Matter:       # q may be left out
        return painted(q.low * uv[1], 1.0)

    # the game
    sky = Pass(skies.dusk, low=(0.3, 0.1, 0.1))
    sky.set(low=(0.2, 0.1, 0.2))                       # whenever something changes; kept when the shader is reloaded
    sky.draw(gbuffer, camera, t)                       # writes surfaces: after GBuffer.wipe(), before the actors, or over them

A struct among the parameters is followed: with Pass(…, wind=wind.state) every draw sees the wind as it is then.

`Live` follows a file of such shaders, or of any kernels:

    live = Live(skies)                                 # a module or a path
    sky = Pass(live, "dusk", low=(0.3, 0.1, 0.1));  launch(self, live.k_fog, …)      # always the newest version
    live.poll()                                        # between frames, while developing

A saved file is run and compiled at once, which holds up the game for as long as the compiler needs (0.25 s for two small
shaders on the GPU). If anything fails, or something is missing that the game has already used, the old version stays and
`live.error` says what is wrong and in which line. Only that one file is followed, not what it imports.
Its structs are new types each time: get them as live.Sky, don't keep the class."""

from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
import time
import traceback
import typing

import warp as wp

from .gbuffer import Surface, put_surface
from .launch import launch


@wp.struct
class Matter:
    """What a shader says about a pixel: the arguments of put_surface(). A new one is all 0, so it is not there: set alpha."""
    albedo: wp.vec3
    alpha: float
    lit: float
    normal: wp.vec2
    gloss: float
    emit: wp.vec3
    solid: float
    far: float


@wp.func
def painted(c: wp.vec3, far: float):
    """Shown in this colour (linear light) whatever light falls on it: skies."""
    m = Matter()
    m.albedo = c
    m.alpha = 1.0
    m.far = far
    return m


@wp.func
def lit(c: wp.vec3, far: float):
    """Of this colour (linear light), seen by the light that falls on it: hills, ground."""
    m = painted(c, far)
    m.lit = 1.0
    return m


def surface(fn):
    """Decorator: (p: vec2, uv: vec2, t: float[, q: a wp.struct]) -> Matter becomes a shader for Pass. It stays an ordinary
    Warp function, so shaders can call each other."""
    hints = typing.get_type_hints(fn)
    if hints.pop("return", Matter) is not Matter:
        raise TypeError(f"{fn.__name__}: a surface shader returns a Matter")
    kinds = list(hints.values())
    if kinds[:3] != [wp.vec2, wp.vec2, float] or len(kinds) > 4 or len(kinds) == 4 and not hasattr(kinds[3], "vars"):
        raise TypeError(f"{fn.__name__}: the arguments of a surface shader are (p: wp.vec2, uv: wp.vec2, t: float), and maybe a "
                        "wp.struct")
    f = wp.func(fn)

    if len(kinds) == 4:
        def k(g: Surface, corner: wp.vec2, t: float, q: None):
            y, x = wp.tid()
            at = wp.vec2(float(x) + 0.5, float(y) + 0.5)
            m = f(corner + at, wp.vec2(at[0] / float(g.W), at[1] / float(g.H)), t, q)
            if m.alpha > 0.0:
                put_surface(g, y, x, m.albedo, wp.min(m.alpha, 1.0), m.lit, m.normal, m.gloss, m.emit, m.solid, m.far)
        k.__annotations__["q"] = kinds[3]
    else:
        def k(g: Surface, corner: wp.vec2, t: float):
            y, x = wp.tid()
            at = wp.vec2(float(x) + 0.5, float(y) + 0.5)
            m = f(corner + at, wp.vec2(at[0] / float(g.W), at[1] / float(g.H)), t)
            if m.alpha > 0.0:
                put_surface(g, y, x, m.albedo, wp.min(m.alpha, 1.0), m.lit, m.normal, m.gloss, m.emit, m.solid, m.far)
    f.params = kinds[3] if len(kinds) == 4 else None
    # in the shader's own module, so that it is compiled, and reloaded, with it
    f.kernel = wp.kernel(k, name=f"k_{fn.__name__}", module=wp.get_module(fn.__module__), enable_backward=False)
    return f


class Pass:
    """A surface shader over the whole canvas, with its parameters. shader: made by @surface; or a Live and its name there."""

    def __init__(self, shader, name=None, **params):
        self.source, self.name = shader, name
        self.values, self.shader, self.q = {}, None, None
        self._fresh()
        self.set(**params)

    def set(self, **params):
        for k, v in params.items():
            if self.q is None or k not in self.q._cls.vars:
                raise TypeError(f"the shader {self.shader.__name__} has no parameter {k!r}")
            self._put(k, v)
            self.values[k] = v
        self.nested = [k for k, v in self.values.items() if hasattr(v, "_cls")]

    def _put(self, k, v):
        kind = self.q._cls.vars[k].type
        setattr(self.q, k, kind(*v) if isinstance(v, (tuple, list)) else v)

    def _fresh(self):
        s = self.source if self.name is None else getattr(self.source, self.name)
        if s is self.shader:
            return
        if not hasattr(s, "kernel"):
            raise TypeError(f"{getattr(s, '__name__', s)!r} isn't a surface shader: it lacks @surface")
        self.shader, self.q = s, s.params() if s.params else None
        self.__dict__.pop("_cmds", None)                      # (launch()'s: they would keep every old version alive)
        self._refill(self.values)

    def _refill(self, names):
        for k in names:                                       # what this version of the shader still has
            if self.q is not None and k in self.q._cls.vars:
                try:
                    self._put(k, self.values[k])
                except Exception:                             # it is of another type now: 0 until it is set again
                    pass

    def draw(self, gbuffer, camera=(0, 0), t=0.0):
        """camera: the world position of the canvas's top left corner. t: seconds; a shader gets it as float32, so after ten
        hours it moves in steps of 4 ms."""
        self._fresh()
        self._refill(self.nested)                             # (Warp copies a struct into another: its owner may have changed it)
        args = [gbuffer.g, wp.vec2(math.floor(camera[0]), math.floor(camera[1])), float(t)]
        launch(self, self.shader.kernel, dim=(gbuffer.H, gbuffer.W), device=gbuffer.dev,
               inputs=args if self.q is None else [*args, self.q])


class Live:
    """The newest version of a Python file that works. Its functions, kernels and structs are attributes: live.k_fog."""

    def __init__(self, source, dev=None, every=0.25):
        self.dev, self.every, self.error, self.count = dev, every, None, 0   # count: reloads so far
        self._next, self._used = 0.0, set()
        if isinstance(source, (str, os.PathLike)):
            self._path = os.path.abspath(source)
            self._base = os.path.splitext(os.path.basename(self._path))[0]
            self._stamp = self._look()
            self._module = self._load()
        else:
            self._path, self._base, self._module = os.path.abspath(source.__file__), source.__name__, source
            self._stamp = self._look()

    def __getattr__(self, name):
        if name.startswith("_"):                              # (not in its own dict: there is nothing to look in yet)
            raise AttributeError(name)
        v = getattr(self._module, name)
        self._used.add(name)
        return v

    def poll(self, now=False):
        """Loads the file again if it was saved; True if there is a new version. Looks at most every `every` seconds."""
        t = time.monotonic()
        if t < self._next and not now:
            return False
        self._next = t + self.every
        stamp = self._look()
        if stamp is None or stamp == self._stamp:             # (None: being replaced just now)
            return False
        self._stamp = stamp
        try:
            new = self._load()
            if gone := [n for n in sorted(self._used) if not _still(getattr(self._module, n), getattr(new, n, None))]:
                self._forget(new.__name__)                    # half saved, as a rule
                raise NameError(f"{', '.join(gone)}: used by the game, but not there any more")
        except Exception as e:
            self.error = self._explain(e)
            print(f"kor: {os.path.basename(self._path)} not reloaded: {self.error}", file=sys.stderr)
            return False
        self._forget(self._module.__name__)
        self._module, self.error = new, None
        self.count += 1
        return True

    def _look(self):
        try:
            s = os.stat(self._path)
        except OSError:
            return None
        return (s.st_mtime_ns, s.st_size) if s.st_size else None    # (empty: just being saved)

    def _load(self):
        """Runs the file as a module of its own name: Warp keeps its kernels apart from the old ones, which stay usable."""
        Live._serial += 1
        name = f"{self._base}__live{Live._serial}"            # (with the package in front, relative imports work)
        spec = importlib.util.spec_from_file_location(name, self._path)
        m = importlib.util.module_from_spec(spec)
        with open(self._path, "rb") as f:                     # not through the loader: its .pyc cache knows whole seconds only
            code = f.read()
        sys.modules[name] = m
        try:
            exec(compile(code, self._path, "exec"), m.__dict__)
            if name in _warp().user_modules:                  # there are kernels in it: compile them now, not in a frame
                wp.load_module(name, device=self.dev or wp.get_preferred_device())
        except BaseException:
            self._forget(name)
            raise
        return m

    _serial = 0

    def _forget(self, name):
        if "__live" in name:                                  # (a module the game imported itself stays)
            sys.modules.pop(name, None)
            modules = _warp().user_modules
            if old := modules.pop(name, None):                # kor.gbuffer's module, for one, knows who uses it
                for m in modules.values():
                    getattr(m, "dependents", set()).discard(old)

    def _explain(self, e):
        text = "".join(traceback.format_exception_only(e)).strip()
        at = re.findall(r'Error while parsing function "(\w+)" at (.*):(\d+):\n(.*)\n;', text)
        if at:                                                # Warp tells the whole way there: only its end is of interest
            fn, path, line, code = at[-1]
            where = "" if path == self._path else f"{path}, "
            return f"{where}line {line}, in {fn}: {code.strip()}\n    {text[text.rindex(code) + len(code) + 2:]}"
        lines = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == self._path]
        return f"line {lines[-1]}: {text}" if lines and not isinstance(e, SyntaxError) else text


def _still(old, new):
    """Can `new` take the place of `old` in the game?"""
    return new is not None and hasattr(new, "kernel") >= hasattr(old, "kernel") and \
        isinstance(new, wp.Kernel) >= isinstance(old, wp.Kernel)


def _warp():
    return sys.modules[wp.launch.__module__]
