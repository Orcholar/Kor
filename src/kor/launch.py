"""Kernel launches with almost no host cost.

`launch()` keeps a `wp.Launch` per call site and re-packs only the arguments that changed. `FrameGraph` collects a frame's
launches and hands them to the GPU as one CUDA graph: 24 launches cost ~200 µs of host time on Windows one by one, ~8 µs
as a graph, plus ~1.2 µs per launch whose arguments changed (RTX 3060 Ti, 2026-12-31). `upload()` sends host data as
a launch, so it joins the graph too: ~30 µs less than wp.copy.

Inside a FrameGraph launches wait for the end of the frame, while copies and readbacks run at once. Warp's own calls
(wp.copy, assign, numpy(), fill_, a bare wp.launch …) are watched: one that would overtake a waiting launch first submits
what is waiting. Code that reaches the device in another way calls `staging(array)` or `flush()` before it."""

from __future__ import annotations

import ctypes
import functools
import math
import sys

import numpy as np
import warp as wp

_FIXED = frozenset((int, float, bool, type(None), wp.array))   # the same object → the same argument


def launch(owner, kernel, dim, inputs, device):
    """wp.launch, replayed. The first launch from a call site records a `wp.Launch` (record_cmd=True); later ones
    re-pack only the arguments that changed (another array, number or vector; a struct whose contents differ, also when
    it was changed in place) and replay it. wp.launch re-validates and re-packs every argument on every call: ~48% of the
    render thread's time at ~17 launches/frame (nsys Python sampling, 2026-11-24). Commands live on `owner`, so they go
    with the scene. Inside a FrameGraph (`with renderer.graph:`) the launch only waits; the FrameGraph submits it."""
    n = dim if isinstance(dim, int) else math.prod(dim)
    if not n:
        return                                              # nothing to do (wp.launch is a no-op too)
    cmds = owner.__dict__.get("_cmds")
    if cmds is None:
        cmds = owner._cmds = {}
    rec = _RECORDING
    if rec is not None and device is not rec.dev and wp.get_device(device) != rec.dev:
        rec = None                                          # another device's work isn't part of this frame's graph
    site = (kernel, sys._getframe(1).f_lineno)              # the call site: one kernel may be launched from several
    if rec is not None:                                     # one command per launch of the frame (a call site in a
        occ = rec.occ.get(site, 0)                          # loop gets one per iteration: its params must survive
        rec.occ[site] = occ + 1                             # until the frame is submitted)
        key = site + (occ,)
    else:
        key = site
    ent = cmds.get(key)
    if ent is None:
        cmd = wp.launch(kernel, dim=dim, inputs=inputs, device=device, record_cmd=True)
        cmd.version = 0
        cmd.kp = ctypes.cast(cmd.params_addr, ctypes.c_void_p).value if cmd.params_addr else None
        cmd.node = cmd.roots = None                         # (FrameGraph's)
        cmd.held = {}
        cmds[key] = [cmd, dim, list(inputs)]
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
            if tv in _FIXED and (v is o or (tv is type(o) and tv is not wp.array and v == o)):
                continue
            prm = params[i + 1]                             # (params[0] is the launch bounds)
            tp = type(prm)
            # numbers, vectors and structs are written into the packed parameter in place (0.08 µs instead of 1.4 µs
            # for set_param_at_index); its address doesn't change, so params_addr stays valid
            if (tv is float and tp is ctypes.c_float) or (tv is int and tp is ctypes.c_int32):
                prm.value = v
            elif tv is tp and isinstance(v, ctypes.Array):  # wp.vec3 etc.
                if bytes(v) == bytes(prm):
                    continue
                ctypes.memmove(ctypes.addressof(prm), ctypes.addressof(v), ctypes.sizeof(prm))
            elif i in cmd.held and tv is type(o):           # a struct: its bytes say whether anything in it changed
                now = v.__ctype__()
                raw = bytes(now)
                if raw == cmd.held[i][0]:
                    last[i] = v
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
    if not _is_struct(v):
        return []
    return [a for f in v._cls.vars for a in _arrays(getattr(v, f))]


# ── data for the device ──
@wp.kernel
def k_upload(dst: wp.array(dtype=wp.uint32), src: wp.array(dtype=wp.uint32), at: int, n: int, serial: int,
             begun: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if i == 0:
        begun[0] = serial
    if i < n:
        dst[i] = src[at + i]


class _Ring:
    """Pinned memory for the last few uploads to one array. The GPU reads a slot some time after it was written, so a slot
    may be written again only once it was read: every upload notes its serial number as it begins, and by then all
    launches before it are done."""

    SLOTS = 8

    def __init__(self, dest):
        self.dest, d = dest, dest.device
        self.item = wp.types.type_size_in_bytes(dest.dtype)
        if self.item % 4 or not dest.is_contiguous:
            raise ValueError("upload() needs a contiguous array of whole 32-bit words")
        self.words = dest.size * self.item // 4
        self.serial, self.dim = 0, 256
        self.host = wp.zeros(self.words * self.SLOTS, dtype=wp.uint32, device="cpu", pinned=True)
        self.flag = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=True)
        self.begun = self.flag.numpy()
        self.dst, self.src, self.done = (wp.array(ptr=p, shape=n, dtype=t, device=d) for p, n, t in (   # the GPU sees pinned
            (dest.ptr, self.words, wp.uint32), (self.host.ptr, self.words * self.SLOTS, wp.uint32),     # memory at the same
            (self.flag.ptr, 1, wp.int32)))                                                              # address
        self.dst._ref = dest                                # (a view of it, for the watch on copies)

    def send(self, data, n):
        self.serial += 1
        if self.begun[0] <= self.serial - self.SLOTS:       # the GPU is this far behind
            flush()
            wp.synchronize_device(self.dest.device)
        at, words = self.serial % self.SLOTS * self.words, n * self.item // 4
        ctypes.memmove(self.host.ptr + 4 * at, data.ctypes.data, 4 * words)
        while self.dim < words:
            self.dim *= 2                                   # grows to what it needs, then stays
        launch(self, k_upload, dim=self.dim, device=self.dest.device,
               inputs=[self.dst, self.src, at, words, self.serial, self.done])


def upload(owner, dest, data, count=None):
    """The first `count` rows of the numpy array `data` → the array `dest`: wp.copy(…, count=…) for data that changes
    every frame. It is a launch, so it keeps its place among the launches: writing the same array twice in one frame is
    fine. `data` may be changed as soon as this returns."""
    n = len(data) if count is None else count
    if n <= 0:
        return
    data = np.ascontiguousarray(data[:n])
    rings = owner.__dict__.setdefault("_rings", {})
    ring = rings.get(id(dest))
    if ring is None or (ring.dest if dest.device.is_cuda else ring[0]) is not dest:
        ring = rings[id(dest)] = _Ring(dest) if dest.device.is_cuda else (dest, dest.numpy())
    if not dest.device.is_cuda:                             # launches run at once there: so does this
        ring[1][:n] = data.reshape(ring[1][:n].shape)
        return
    if n > dest.size or data.nbytes != n * ring.item:
        raise ValueError(f"upload: {data.shape} {data.dtype} into {dest.shape} of {ring.item} bytes each")
    ring.send(data, n)


# ── the frame as one graph ──
_RECORDING = None                                           # the FrameGraph collecting the current frame, if any


def flush():
    """Submit the launches that wait in the current FrameGraph, if any."""
    if _RECORDING is not None:
        _RECORDING.flush()


def staging(*arrays):
    """Call before touching device arrays past launch(), upload() and Warp's own calls (raw pointers, wp.Bvh …): submits the
    waiting launches if one of them uses any of these arrays."""
    rec = _RECORDING
    if rec is not None and rec.calls and rec.uses(arrays):
        rec.flush()


def _root(a):
    """An array and its slices share memory: the address of the array they all come from."""
    while getattr(a, "_ref", None) is not None and isinstance(a._ref, wp.array):
        a = a._ref
    return a.ptr


def _watch_warp():
    """Warp's calls that act at once must not overtake the launches that wait. Installed with the first FrameGraph;
    outside a frame it costs one comparison per call."""
    ctx = sys.modules[wp.launch.__module__]
    if getattr(ctx.copy, "_kor", False):
        return

    def before(fn, check):
        @functools.wraps(fn)
        def call(*a, **kw):
            if _RECORDING is not None:
                check(*a, **kw)
            return fn(*a, **kw)
        call._kor = True
        return call

    def bare(*a, record_cmd=False, **kw):
        if not record_cmd:
            flush()

    def copied(dest=None, src=None, *a, **kw):
        staging(*(x for x in (dest, src) if isinstance(x, wp.array)))

    checks = dict(launch=bare, copy=copied)
    for name in ("launch_tiled", "capture_launch", "synchronize", "synchronize_device", "synchronize_stream", "record_event"):
        checks[name] = lambda *a, **kw: flush()
    for name, check in checks.items():
        fn = before(getattr(ctx, name), check)
        for mod in (ctx, wp):                               # its own code calls it by either
            setattr(mod, name, fn)
    for name in ("fill_", "zero_"):
        setattr(wp.array, name, before(getattr(wp.array, name), lambda a, *_, **kw: staging(a)))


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
        self.known, self.looked = set(), 0                  # arrays the waiting launches use, and how many were looked at
        self.stats = {"graph": 0, "direct": 0, "captures": 0}   # submissions either way, and chains built

    def __enter__(self):
        global _RECORDING
        if self.enabled and _RECORDING is None:
            self.calls, self.occ, self.part = [], {}, 0
            self.known, self.looked = set(), 0
            _RECORDING = self
        return self

    def __exit__(self, *exc):
        global _RECORDING
        if _RECORDING is not self:
            return False
        if exc[0] is None:
            self.flush()
        _RECORDING = None
        self.calls = []
        return False

    def uses(self, arrays):
        """Does a waiting launch use memory of any of these arrays?"""
        for cmd in self.calls[self.looked:]:
            if cmd.roots is None:
                held = [a for a in (cmd.fwd_args_now if hasattr(cmd, "fwd_args_now") else ())]
                cmd.roots = {_root(a) for a in held}
            self.known |= cmd.roots
        self.looked = len(self.calls)
        return any(_root(a) in self.known for a in arrays)

    def flush(self):
        calls, self.calls = self.calls, []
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
        """A launch as graph-node parameters. Warp decides how a launch is split into blocks, so ask it once per kernel: capture
        one launch and look. Other sizes follow from that (up to 2^24 threads, where Warp starts to use a second axis)."""
        n = cmd.bounds.size
        kind = self.kinds.get(cmd.kernel)
        if kind is None or kind[1] is not cmd.module_exec or not kind[2] or n > 1 << 24:
            with wp.ScopedCapture(device=self.dev, force_module_load=False) as cap:
                cmd.launch()
            prm = self.cu.node_params(cap.graph.graph)
            plain = (prm.gridDimX, prm.gridDimY, prm.gridDimZ) == (-(-n // prm.blockDimX), 1, 1)
            kind = self.kinds[cmd.kernel] = (prm, cmd.module_exec, plain or n > 1 << 24, cap.graph)
        node = type(kind[0]).from_buffer_copy(kind[0])
        if n <= 1 << 24 and kind[2]:
            node.gridDimX, node.gridDimY, node.gridDimZ = -(-n // node.blockDimX), 1, 1
        node.kernelParams, node.extra = cmd.kp, None
        return node
