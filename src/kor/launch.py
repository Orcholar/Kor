"""Kernel launches with almost no host cost.

`launch()` keeps a `wp.Launch` per call site and re-packs only the arguments that changed. `FrameGraph` collects a frame's
launches and hands them to the GPU as one CUDA graph: 24 launches cost ~200 µs of host time on Windows one by one, ~50 µs
as a graph, ~80 µs when each has a changed argument (best of 600, all included; RTX 3060 Ti, 2026-12-31). `upload()` sends
host data as a launch: no cheaper than wp.copy to speak of (~16 against ~19 µs), but it keeps its place in the graph.

Inside a FrameGraph launches wait for the end of the frame, while copies and readbacks run at once. Warp's own calls
(wp.copy, assign, numpy(), fill_, a bare wp.launch …) are watched: one that would overtake a waiting launch first submits
what is waiting. Code that reaches the device in another way calls `staging(array)` or `flush()` before it.
Launches of other threads don't join the frame. But let them wait until the frame's kernels have all run once: a kernel
that is new to a FrameGraph is captured for a moment, and CUDA refuses the work of other threads meanwhile."""

from __future__ import annotations

import ctypes
import functools
import math
import sys
import threading
import weakref

import numpy as np
import warp as wp

_FIXED = frozenset((int, float, bool, str, type(None), wp.array))   # the same object → the same argument
_VALUES = frozenset((int, float, bool, tuple, np.float32, np.float64, np.int32, np.int64, np.bool_))    # … and == says so


def launch(owner, kernel, dim, inputs, device):
    """wp.launch, replayed. The first launch from a call site records a `wp.Launch` (record_cmd=True); later ones
    re-pack only the arguments that changed (another array, number or vector; a struct whose contents differ, also when
    it was changed in place) and replay it. wp.launch re-validates and re-packs every argument on every call: ~48% of the
    render thread's time at ~17 launches/frame (nsys Python sampling, 2026-11-24). Commands live on `owner`, so they go
    with the scene. Inside a FrameGraph (`with renderer.graph:`) the launch only waits; the FrameGraph submits it."""
    if type(dim) not in (int, tuple):
        dim = tuple(dim) if np.ndim(dim) else int(dim)      # (a list could be changed later: it is compared with the next)
    n = dim if isinstance(dim, int) else math.prod(dim)
    if not n:
        return                                              # nothing to do (wp.launch is a no-op too)
    where = getattr(device or wp.get_device(), "alias", device)
    cmds = owner.__dict__.get("_cmds")
    if cmds is None:
        cmds = owner._cmds = {}
    rec = _RECORDING
    if rec is not None and (rec.thread != threading.get_ident() or
                            device is not rec.dev and wp.get_device(device) != rec.dev):
        rec = None                                          # another thread's or device's work isn't part of this frame
    line = sys._getframe(1).f_lineno                        # the call site: one kernel may be launched from several
    if rec is not None:                                     # one command per launch of the frame (a call site in a
        site = (id(cmds), kernel, line)                     # loop gets one per iteration: its params must survive
        occ = rec.occ.get(site, 0)                          # until the frame is submitted). Counted per owner: which
        rec.occ[site] = occ + 1                             # of them draw, and in what order, may change every frame
        key = (kernel, line, where, occ)
    else:
        key = (kernel, line, where)                         # (a command belongs to its device: replayed on another, it
                                                            # would read that one's addresses)
    ent = cmds.get(key)
    if ent is None:
        cmd = wp.launch(kernel, dim=dim, inputs=inputs, device=device, record_cmd=True)
        cmd.version = 0
        cmd.kp = ctypes.cast(cmd.params_addr, ctypes.c_void_p).value if cmd.params_addr else None
        cmd.node = cmd.roots = None                         # (FrameGraph's)
        cmd.held = {}
        cmd.args = list(inputs)
        cmds[key] = [cmd, dim, cmd.args]
        for i, v in enumerate(inputs):
            _own(cmd, i, v)
    else:
        cmd, last_dim, last = ent
        if dim != last_dim:
            cmd.set_dim(dim)
            ent[1] = dim
            cmd.version += 1
            cmd.node = None
        params = cmd.params
        for i, v in enumerate(inputs):
            o = last[i]
            tv = type(v)
            if (v is o and tv in _FIXED) or (tv is type(o) and tv in _VALUES and v == o):
                continue
            prm = params[i + 1]                             # (params[0] is the launch bounds)
            tp = type(prm)
            # numbers, vectors and structs are written into the packed parameter in place (0.08 µs instead of 1.4 µs
            # for set_param_at_index); its address doesn't change, so params_addr stays valid
            if (tp is ctypes.c_float and tv in _VALUES and tv is not tuple) or (tp is ctypes.c_int32 and tv is int):
                prm.value = v
            elif tv is tp and isinstance(v, ctypes.Array):  # wp.vec3 etc.
                if bytes(v) == bytes(prm):
                    continue
                ctypes.memmove(ctypes.addressof(prm), ctypes.addressof(v), ctypes.sizeof(prm))
            elif i in cmd.held and tv is type(o):           # a struct: its bytes say whether anything in it changed
                now = v.__ctype__()
                raw = bytes(now)
                if raw == cmd.held[i][0]:
                    continue
                ctypes.memmove(ctypes.addressof(prm), raw, len(raw))
                cmd.held[i] = (raw, _arrays(v))
                cmd.roots = None
            else:
                cmd.set_param_at_index(i, v)
                _own(cmd, i, v)
                cmd.roots = None
            cmd.version += 1
            last[i] = v                                     # (keeps the array alive while the command points at it)
    if rec is not None:
        rec.calls.append(cmd)
    else:
        cmd.launch()


def _is_struct(v):
    return "_ctype" in getattr(v, "__dict__", ()) and not isinstance(v, wp.array)


def _own(cmd, i, v):
    """Warp packs a struct or vector by pointing at the caller's own object. A launch that waits (or one compared with the
    last) needs a copy of its own, or a later change to that object would reach back into it."""
    p = cmd.params[i + 1]
    cmd.held.pop(i, None)
    if _is_struct(v):
        raw = bytes(p)
        cmd.held[i] = (raw, _arrays(v))
    elif not (isinstance(p, ctypes.Array) and p is v):
        return
    p = cmd.params[i + 1] = type(p).from_buffer_copy(p)
    if cmd.params_addr:
        cmd.params_addr[i + 1] = ctypes.c_void_p(ctypes.addressof(p))


def _arrays(v):
    """The arrays among an argument's fields, however deep. Held so that a waiting launch keeps them alive."""
    if isinstance(v, wp.array):
        return [v]
    if isinstance(v, wp.indexedarray):
        return [a for a in (v.data, *v.indices) if a is not None]
    if not _is_struct(v):
        return []
    return [a for f in v._cls.vars for a in _arrays(getattr(v, f))]


# ── data for the device ──
@wp.kernel
def k_upload(dst: wp.array(dtype=wp.uint32), to: int, src: wp.array(dtype=wp.uint32), at: int, n: int,
             serial: int, begun: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if i == 0:
        begun[0] = serial
    if i < n:
        dst[to + i] = src[at + i]


class _Ring:
    """Pinned memory for the last few uploads to one array (or slices of it). The GPU reads a slot some time after it was
    written, so a slot may be written again only once it was read: every upload notes its serial number as it begins, and by
    then all launches before it are done."""

    SLOTS = 8

    def __init__(self, root, words):
        d = root.device
        self.root, self.words = weakref.ref(root), words    # (not ours to keep alive: see upload())
        self.serial = 0
        self.host = wp.zeros(self.words * self.SLOTS, dtype=wp.uint32, device="cpu", pinned=True)
        self.flag = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=True)
        self.begun = self.flag.numpy()
        # (the GPU sees pinned memory at the same address)
        self.dst, self.src, self.done = (wp.array(ptr=p, shape=n, dtype=t, device=d) for p, n, t in (
            (root.ptr, root.capacity // 4, wp.uint32), (self.host.ptr, self.words * self.SLOTS, wp.uint32),
            (self.flag.ptr, 1, wp.int32)))

    def send(self, dest, data, dim):
        self.serial += 1
        if self.begun[0] <= self.serial - self.SLOTS:       # the GPU is this far behind
            flush()
            wp.synchronize_device(dest.device)
        at = self.serial % self.SLOTS * self.words
        ctypes.memmove(self.host.ptr + 4 * at, data.ctypes.data, data.nbytes)
        launch(self, k_upload, dim=dim, device=dest.device,
               inputs=[self.dst, (dest.ptr - self.dst.ptr) // 4, self.src, at, data.nbytes // 4, self.serial, self.done])
        rec = _RECORDING
        if rec is not None and rec.thread == threading.get_ident():
            rec.keep.append(dest)                           # (until it is submitted)


@functools.lru_cache(maxsize=256)
def _layout(dtype):
    """Bytes per element, and numpy's type for the numbers in it (None: a struct, taken as it is)."""
    try:
        kind = np.dtype(wp.dtype_to_numpy(getattr(dtype, "_wp_scalar_type_", dtype)))
    except TypeError:
        kind = None
    return wp.types.type_size_in_bytes(dtype), kind


def upload(owner, dest, data, count=None):
    """The first `count` rows of the numpy array `data` → the start of the array `dest`: wp.copy() for data that changes
    every frame. It is a launch, so it keeps its place among the launches: writing the same array twice in one frame is
    fine. `data` may be changed as soon as this returns; numbers of another type are converted to those of `dest`."""
    n = len(data) if count is None else count
    if n <= 0:
        return
    item, kind = _layout(dest.dtype)
    if item % 4 or not dest.is_contiguous:                  # (on the CPU too, where it would work: tests run there)
        raise ValueError("upload() needs a contiguous array of whole 32-bit words")
    data = np.ascontiguousarray(data[:n], kind)
    if len(data) != n or data.nbytes % item or data.nbytes > dest.size * item:
        raise ValueError(f"upload: {data.shape} {data.dtype} into {dest.shape} of {item} bytes each")
    if not dest.device.is_cuda:                             # launches run at once there: so does this
        ctypes.memmove(dest.ptr, data.ctypes.data, data.nbytes)
        return
    root, rings = _base(dest), owner.__dict__.setdefault("_rings", {})
    dim = max(256, 1 << (data.nbytes // 4 - 1).bit_length())                 # (steps: a new size costs a little)
    ring = rings.get(root.ptr)
    if ring is None or ring.root() is not root or ring.words < dim:         # new, too small, or its array is gone and
        old = [k for k, r in rings.items() if r.root() is None or k == root.ptr]          # this one took its place
        if old:                                             # the GPU may still be reading from them
            flush()
            wp.synchronize_device(dest.device)
            for k in old:
                del rings[k]
        ring = rings[root.ptr] = _Ring(root, max(dim, min(root.capacity // 4, 1 << 16)))      # (big ones start small)
    ring.send(dest, data, dim)


# ── the frame as one graph ──
_RECORDING = None                                           # the FrameGraph collecting the current frame, if any


def flush():
    """Submit the launches that wait in the current FrameGraph, if any."""
    rec = _RECORDING
    if rec is not None and rec.thread == threading.get_ident():
        rec.flush()


def staging(*arrays):
    """Call before touching device arrays past launch(), upload() and Warp's own calls (raw pointers, other libraries): submits the
    waiting launches if one of them uses any of these arrays."""
    rec = _RECORDING
    if rec is not None and rec.calls and rec.thread == threading.get_ident() and rec.uses(arrays):
        rec.flush()


def _base(a):
    """An array and its slices share memory: the array they all come from."""
    while isinstance(getattr(a, "_ref", None), wp.array):
        a = a._ref
    return a


def _root(a):
    return _base(a).ptr


def _roots(cmd):
    if cmd.roots is None:
        held = [a for i, v in enumerate(cmd.args) for a in (cmd.held[i][1] if i in cmd.held else _arrays(v))]
        cmd.roots = {_root(a) for a in held}
    return cmd.roots


def _watch_warp():
    """Warp's calls that act at once must not overtake the launches that wait. Installed with the first FrameGraph;
    outside a frame it costs one comparison per call."""
    ctx = sys.modules[wp.launch.__module__]
    if getattr(ctx.copy, "_kor", False):
        return
    asleep = []                                             # FrameGraphs that wait for the app's own capture to end

    def watch(places, name, check):
        fn = getattr(places[0], name, None)
        if fn is None:
            return                                          # (another version of Warp)

        @functools.wraps(fn)
        def call(*a, **kw):
            rec = _RECORDING                                # (once: another thread's frame may end at any moment)
            if rec is not None and rec.thread == threading.get_ident():
                check(*a, **kw)
            return fn(*a, **kw)
        call._kor = True
        for p in places:
            setattr(p, name, call)

    def bare(*a, record_cmd=False, **kw):
        if not record_cmd:
            flush()

    def copied(dest=None, src=None, *a, **kw):
        staging(*_arrays(dest), *_arrays(src))

    every = lambda *a, **kw: flush()
    own = lambda a, *_, **kw: staging(*_arrays(a))
    both = (ctx, wp)                                        # its own code calls these by either name
    watch(both, "launch", bare)
    watch(both, "copy", copied)
    for name in ("launch_tiled", "capture_launch", "synchronize", "synchronize_device", "synchronize_stream", "record_event",
                 "wait_stream"):
        watch(both, name, every)
    for name in ("numpy", "fill_", "zero_"):
        watch((wp.array,), name, own)
        watch((wp.indexedarray,), name, own)
    for cls, name in ((ctx.Launch, "launch"), (wp.Bvh, "__init__"), (wp.Bvh, "refit"), (wp.Bvh, "rebuild"),
                      (wp.Mesh, "__init__"), (wp.Mesh, "refit"), (wp.HashGrid, "build"), (wp.Volume, "__init__"),
                      *((wp.Texture, n) for n in ("__init__", "copy_from", "copy_to") if hasattr(wp, "Texture")),
                      (wp.RegisteredGLBuffer, "unmap")):
        watch((cls,), name, every)
    for name in ("array_scan", "array_sum", "array_inner", "radix_sort_pairs", "segmented_sort_pairs", "runlength_encode"):
        watch((wp.utils,), name, every)
    begin, end = ctx.capture_begin, ctx.capture_end

    @functools.wraps(begin)
    def capture_begin(*a, **kw):                            # the app captures a graph of its own: launches go into that
        global _RECORDING
        rec = _RECORDING
        if rec is None or rec.thread != threading.get_ident():
            return begin(*a, **kw)
        rec.flush()
        _RECORDING = None
        try:
            r = begin(*a, **kw)
        except BaseException:
            _RECORDING = rec
            raise
        asleep.append(rec)
        return r

    @functools.wraps(end)
    def capture_end(*a, **kw):
        global _RECORDING
        try:
            return end(*a, **kw)
        finally:
            if asleep and asleep[-1].thread == threading.get_ident():
                rec = asleep.pop()
                if rec.open and _RECORDING is None:         # (else its frame ended before the capture did)
                    _RECORDING = rec
    ctx.capture_begin = wp.capture_begin = capture_begin
    ctx.capture_end = wp.capture_end = capture_end


class _CUDADriver:
    """The CUDA driver calls Warp doesn't wrap: graphs whose nodes can be changed after they are built."""

    class KernelNodeParams(ctypes.Structure):               # CUDA_KERNEL_NODE_PARAMS_v2
        _fields_ = [("func", ctypes.c_void_p), ("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint),
                    ("gridDimZ", ctypes.c_uint), ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint),
                    ("blockDimZ", ctypes.c_uint), ("sharedMemBytes", ctypes.c_uint),
                    ("kernelParams", ctypes.c_void_p), ("extra", ctypes.c_void_p), ("kern", ctypes.c_void_p),
                    ("ctx", ctypes.c_void_p)]

    def __init__(self):
        lib = self.lib = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        self.set_params, self.enable = lib.cuGraphExecKernelNodeSetParams_v2, lib.cuGraphNodeSetEnabled
        self.launch, self.push, self.pop = lib.cuGraphLaunch, lib.cuCtxPushCurrent_v2, lib.cuCtxPopCurrent_v2
        lib.cuGraphInstantiateWithFlags, lib.cuGraphAddKernelNode_v2   # (AttributeError on a driver without them)

    @staticmethod
    def check(r, what):
        if r != 0:
            raise RuntimeError(f"{what}: CUresult {r}")

    def node_params(self, graph):
        """The parameters of the only node of a captured graph."""
        cnt, node, prm = ctypes.c_size_t(1), ctypes.c_void_p(), self.KernelNodeParams()
        total = ctypes.c_size_t()
        self.check(self.lib.cuGraphGetNodes(graph, None, ctypes.byref(total)), "cuGraphGetNodes")
        if total.value != 1:
            raise RuntimeError(f"one launch became {total.value} graph nodes")
        self.check(self.lib.cuGraphGetNodes(graph, ctypes.byref(node), ctypes.byref(cnt)), "cuGraphGetNodes")
        self.check(self.lib.cuGraphKernelNodeGetParams_v2(node, ctypes.byref(prm)), "cuGraphKernelNodeGetParams")
        return prm


class _Chain:
    """A CUDA graph of kernel nodes in a row. Any node can become any kernel at any size, and nodes that aren't
    needed are switched off, so one chain serves frames that differ."""

    def __init__(self, cu, size, prm):
        self.cu, self.size, lib = cu, size, cu.lib
        self.graph, self.exe, self.nodes = ctypes.c_void_p(), ctypes.c_void_p(), []
        cu.check(lib.cuGraphCreate(ctypes.byref(self.graph), 0), "cuGraphCreate")
        for i in range(size):
            node = ctypes.c_void_p()
            cu.check(lib.cuGraphAddKernelNode_v2(ctypes.byref(node), self.graph,
                                                 ctypes.byref(self.nodes[-1]) if i else None, ctypes.c_size_t(min(i, 1)),
                                                 ctypes.byref(prm)), "cuGraphAddKernelNode")
            self.nodes.append(node)
        cu.check(lib.cuGraphInstantiateWithFlags(ctypes.byref(self.exe), self.graph, ctypes.c_ulonglong(0)),
                 "cuGraphInstantiate")
        self.seen = [(None, 0)] * size                      # what each node was last given: (command, its version)
        self.on = size

    def launch(self, cmds, stream):
        cu, exe, nodes, seen, byref = self.cu, self.exe, self.nodes, self.seen, ctypes.byref
        for i, cmd in enumerate(cmds):
            c, v = seen[i]
            if c is not cmd or v != cmd.version:
                cu.check(cu.set_params(exe, nodes[i], byref(cmd.node)), "cuGraphExecKernelNodeSetParams")
                seen[i] = (cmd, cmd.version)
        n = len(cmds)
        while self.on != n:
            up = self.on < n
            k = self.on if up else self.on - 1
            cu.check(cu.enable(exe, nodes[k], int(up)), "cuGraphNodeSetEnabled")
            self.on += 1 if up else -1
        cu.check(cu.launch(exe, stream), "cuGraphLaunch")

    def __del__(self):
        if self.exe:
            self.cu.lib.cuGraphExecDestroy(self.exe)
        if self.graph:
            self.cu.lib.cuGraphDestroy(self.graph)


class FrameGraph:
    """Submits a frame's kernel launches as one CUDA graph.

    `with graph:` around the frame collects the launches (see launch()); leaving it gives each node of a chain its
    launch's current parameters (skipped when nothing changed) and launches the chain once. The chain fits any frame: other
    kernels, other sizes and other numbers of launches only cost the changed nodes; it is rebuilt when a frame outgrows it.
    flush() submits what waits so far, for work that can't wait. Anything going wrong with graphs turns them off, and
    the launches go out one by one."""

    FEW = 3                                                 # below this a graph isn't worth it

    def __init__(self, dev, enabled=True):
        self.dev = dev
        self.enabled = bool(enabled and dev.is_cuda)
        self.cu = None
        if self.enabled:
            try:
                self.cu = _CUDADriver()
                _watch_warp()
            except (OSError, AttributeError):
                self.enabled = False
        self.chains = []                                    # one per part of a frame that flush() splits off
        self.kinds = {}                                     # kernel → node parameters to copy
        self.calls, self.occ, self.part = [], {}, 0
        self.keep = []                                      # arrays that only a waiting upload() needs
        self.known, self.looked = set(), 0                  # arrays the waiting launches use, and how many were looked at
        self.thread, self.open = None, False
        self.stats = {"graph": 0, "direct": 0, "captures": 0}   # submissions either way, and chains built

    def __enter__(self):
        global _RECORDING
        if self.enabled and _RECORDING is None and not self.dev.is_capturing:
            self.calls, self.occ, self.part = [], {}, 0
            self.known, self.looked = set(), 0
            self.thread, self.open = threading.get_ident(), True
            _RECORDING = self
        return self

    def __exit__(self, *exc):
        global _RECORDING
        if not self.open or self.thread != threading.get_ident():
            return False
        self.open = False
        if _RECORDING is self:
            try:
                self.flush()                                # after an exception too: what was launched happens, as it
            finally:                                        # does without a graph (Particles, say, count on it)
                _RECORDING = None
        return False

    def uses(self, arrays):
        """Does a waiting launch use memory of any of these arrays?"""
        for cmd in self.calls[self.looked:]:
            self.known |= _roots(cmd)
        self.looked = len(self.calls)
        return any(_root(a) in self.known for a in arrays)

    def flush(self):
        calls, self.calls = self.calls, []
        keep, self.keep = self.keep, []                     # (alive until this returns)
        self.known, self.looked = set(), 0
        if not calls:
            return
        if self.enabled and len(calls) >= self.FEW:
            try:
                self._submit(calls)
                self.stats["graph"] += 1
                return
            except (RuntimeError, OSError, AttributeError, ctypes.ArgumentError) as e:   # never let graphs break the picture
                print(f"kor: CUDA graphs off ({e})", file=sys.stderr)
                self.enabled, self.chains = False, []
        for cmd in calls:
            cmd.launch()
        self.stats["direct"] += 1

    def _submit(self, calls):
        cu, dev = self.cu, self.dev
        for cmd in calls:
            if cmd.node is None:
                cmd.node = self._node(cmd)
        cu.check(cu.push(ctypes.c_void_p(int(dev.context))), "cuCtxPushCurrent")
        try:
            k = self.part
            if k == len(self.chains) or self.chains[k].size < len(calls):
                self.chains[k:k + 1] = [_Chain(cu, -(-len(calls) * 5 // 32) * 8, calls[0].node)]   # room for a quarter more
                self.stats["captures"] += 1
            self.chains[k].launch(calls, ctypes.c_void_p(dev.stream.cuda_stream))
            self.part += 1
        finally:
            cu.pop(ctypes.byref(ctypes.c_void_p()))

    def _node(self, cmd):
        """A launch as graph-node parameters. Warp decides how a launch is split into blocks, so ask it once per kernel:
        capture one launch and look. Other sizes follow from that."""
        n = cmd.bounds.size
        kind = self.kinds.get(cmd.kernel)
        if kind is None or kind[1] is not cmd.module_exec:
            with wp.ScopedCapture(device=self.dev, force_module_load=False) as cap:
                cmd.launch()
            prm = self.cu.node_params(cap.graph.graph)
            if (prm.gridDimX, prm.gridDimY, prm.gridDimZ) != (-(-n // prm.blockDimX), 1, 1):
                raise RuntimeError(f"unexpected grid for {n} threads of {cmd.kernel.key}")
            kind = self.kinds[cmd.kernel] = (prm, cmd.module_exec, cap.graph)   # (the graph owns what prm points at)
        node = type(kind[0]).from_buffer_copy(kind[0])
        node.gridDimX = -(-n // node.blockDimX)
        node.kernelParams, node.extra = cmd.kp, None
        return node
