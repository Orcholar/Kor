"""Kernel launches with almost no host cost: `launch()` records a `wp.Launch` per call site and re-packs only
the arguments that changed; `FrameGraph` records a frame's launches and submits them as one CUDA graph."""

from __future__ import annotations

import ctypes
import math
import sys

import warp as wp


def launch(owner, kernel, dim, inputs, device):
    """wp.launch, replayed. The first launch from a call site records a `wp.Launch` (record_cmd=True); later ones
    re-pack only the arguments that changed (a new array object, a different number) and replay it.
    wp.launch re-validates and re-packs every argument on every call: ~48% of the render thread's time at
    ~17 launches/frame (nsys Python sampling, 2026-11-24). Commands live on `owner`, so they go with the scene.
    Inside a FrameGraph (`with renderer.graph:`) the launch is only recorded; the FrameGraph submits the frame."""
    n = dim if isinstance(dim, int) else math.prod(dim)
    if not n:
        return                                              # nothing to do (wp.launch is a no-op too)
    cmds = owner.__dict__.get("_cmds")
    if cmds is None:
        cmds = owner._cmds = {}
    rec = _RECORDING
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
        cmds[key] = [cmd, dim, list(inputs)]
    else:
        cmd, last_dim, last = ent
        if dim != last_dim:
            cmd.set_dim(dim)
            ent[1] = dim
            cmd.version += 1
        params = cmd.params
        for i, v in enumerate(inputs):
            o = last[i]
            tv = type(v)
            if v is o or (tv is type(o) and tv in (int, float, bool) and v == o):
                continue
            prm = params[i + 1]                             # (params[0] is the launch bounds)
            tp = type(prm)
            # numbers and vectors are written into the packed parameter in place (0.08 µs instead of 1.4 µs for
            # set_param_at_index); its address doesn't change, so params_addr stays valid
            if (tv is float and tp is ctypes.c_float) or (tv is int and tp is ctypes.c_int32):
                prm.value = v
            elif tv is tp and isinstance(v, ctypes.Array):  # wp.vec3 etc.
                if bytes(v) == bytes(prm):
                    last[i] = v
                    continue
                ctypes.memmove(ctypes.addressof(prm), ctypes.addressof(v), ctypes.sizeof(prm))
            else:
                cmd.set_param_at_index(i, v)
            cmd.version += 1
            last[i] = v                                     # (keeps the array alive while the command points at it)
    if rec is not None:
        rec.calls.append((cmd, dim))
    else:
        cmd.launch()


_RECORDING = None                                           # the FrameGraph recording the current frame, if any


class _CUDADriver:
    """The few CUDA driver calls Warp doesn't wrap: walking a captured graph's kernel nodes and changing their
    parameters in the instantiated graph (cuGraphExecKernelNodeSetParams)."""

    class KernelNodeParams(ctypes.Structure):               # CUDA_KERNEL_NODE_PARAMS_v2
        _fields_ = [("func", ctypes.c_void_p), ("gridDimX", ctypes.c_uint), ("gridDimY", ctypes.c_uint),
                    ("gridDimZ", ctypes.c_uint), ("blockDimX", ctypes.c_uint), ("blockDimY", ctypes.c_uint),
                    ("blockDimZ", ctypes.c_uint), ("sharedMemBytes", ctypes.c_uint),
                    ("kernelParams", ctypes.c_void_p), ("extra", ctypes.c_void_p), ("kern", ctypes.c_void_p),
                    ("ctx", ctypes.c_void_p)]

    def __init__(self):
        self.lib = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        self.set_params = self.lib.cuGraphExecKernelNodeSetParams_v2

    def check(self, r, what):
        if r != 0:
            raise RuntimeError(f"{what}: CUresult {r}")

    def kernel_nodes(self, graph):
        """The kernel nodes of a captured (linear) graph in launch order, with their parameters."""
        lib, cnt, ne = self.lib, ctypes.c_size_t(0), ctypes.c_size_t(0)
        self.check(lib.cuGraphGetNodes(graph, None, ctypes.byref(cnt)), "cuGraphGetNodes")
        nodes = (ctypes.c_void_p * cnt.value)()
        self.check(lib.cuGraphGetNodes(graph, nodes, ctypes.byref(cnt)), "cuGraphGetNodes")
        self.check(lib.cuGraphGetEdges(graph, None, None, ctypes.byref(ne)), "cuGraphGetEdges")
        fr, to = (ctypes.c_void_p * max(1, ne.value))(), (ctypes.c_void_p * max(1, ne.value))()
        self.check(lib.cuGraphGetEdges(graph, fr, to, ctypes.byref(ne)), "cuGraphGetEdges")
        succ = {fr[i]: to[i] for i in range(ne.value)}
        if len(succ) != ne.value or cnt.value != ne.value + 1:
            raise RuntimeError("captured frame graph is not a simple chain")
        cur = next(n for n in nodes if n not in set(succ.values()))
        out = []
        while cur is not None:
            t = ctypes.c_int()
            self.check(lib.cuGraphNodeGetType(ctypes.c_void_p(cur), ctypes.byref(t)), "cuGraphNodeGetType")
            if t.value != 0:                                # CU_GRAPH_NODE_TYPE_KERNEL
                raise RuntimeError(f"captured frame graph has a non-kernel node (type {t.value})")
            prm = self.KernelNodeParams()
            self.check(lib.cuGraphKernelNodeGetParams_v2(ctypes.c_void_p(cur), ctypes.byref(prm)),
                       "cuGraphKernelNodeGetParams")
            out.append((ctypes.c_void_p(cur), prm))
            cur = succ.get(cur)
        return out


class FrameGraph:
    """Submits a frame's kernel launches as one CUDA graph instead of ~18 launches (each cuLaunchKernel costs
    10–19 µs of host time on this Windows driver, 2026-11-24).

    `with graph:` around the frame records the launches (see launch()). On exit: if this sequence of
    (kernel, launch dims) has a graph, each node gets its command's current parameters
    (cuGraphExecKernelNodeSetParams, skipped when the command hasn't changed) and the graph is launched once.
    Otherwise the launches go out one by one, and a sequence seen for STABLE frames in a row is captured — so a
    weather transition (snow particle count changing every frame) doesn't re-capture every frame. Anything going
    wrong with graphs turns them off and falls back to plain launches."""

    STABLE = 8
    KEEP = 16

    def __init__(self, dev, enabled=True):
        self.dev = dev
        self.enabled = bool(enabled and dev.is_cuda)
        self.cu = None
        if self.enabled:
            try:
                self.cu = _CUDADriver()
            except (OSError, AttributeError):
                self.enabled = False
        self.graphs = {}                                    # signature → [wp graph, [(node, params)], [(cmd, version)]]
        self.last_sig, self.same = None, 0
        self.calls, self.occ = [], {}
        self.stats = {"graph": 0, "direct": 0, "captures": 0}

    def __enter__(self):
        global _RECORDING
        if self.enabled:
            self.calls, self.occ = [], {}
            _RECORDING = self
        return self

    def __exit__(self, *exc):
        global _RECORDING
        if _RECORDING is not self:
            return False
        _RECORDING = None
        calls = self.calls
        self.calls = []
        if exc[0] is not None:
            return False
        sig = tuple((cmd.kernel, dim) for cmd, dim in calls)
        try:
            g = self.graphs.get(sig)
            if g is None:
                self.same = self.same + 1 if sig == self.last_sig else 0
                self.last_sig = sig
                if self.same >= self.STABLE and calls:
                    g = self._capture(sig, calls)
            if g is not None:
                self._replay(g, calls)
                return False
        except RuntimeError as e:                           # never let graphs break the picture
            print(f"claude fm: CUDA graphs off ({e})", file=sys.stderr)
            self.enabled, self.graphs = False, {}
        for cmd, _ in calls:
            cmd.launch()
        self.stats["direct"] += 1
        return False

    def _capture(self, sig, calls):
        with wp.ScopedCapture(device=self.dev, force_module_load=False) as cap:
            for cmd, _ in calls:
                cmd.launch()
        graph = cap.graph
        wp.capture_launch(graph)                            # instantiates it, and draws this frame
        nodes = self.cu.kernel_nodes(graph.graph)
        if len(nodes) != len(calls):
            raise RuntimeError(f"captured {len(nodes)} kernel nodes for {len(calls)} launches")
        if len(self.graphs) >= self.KEEP:
            self.graphs.pop(next(iter(self.graphs)))
        g = [graph, nodes, [(cmd, cmd.version) for cmd, _ in calls], True]
        self.graphs[sig] = g
        self.stats["captures"] += 1
        return g

    def _replay(self, g, calls):
        graph, nodes, seen, fresh = g
        if fresh:                                           # captured this frame: already launched
            g[3] = False
            self.stats["graph"] += 1
            return
        exe, setp = graph.graph_exec, self.cu.set_params
        for i, (cmd, _) in enumerate(calls):
            last_cmd, last_ver = seen[i]
            if cmd is last_cmd and cmd.version == last_ver:
                continue                                    # the node already has these parameters
            node, prm = nodes[i]
            prm.kernelParams = cmd.kp
            r = setp(exe, node, ctypes.byref(prm))
            if r != 0:
                raise RuntimeError(f"cuGraphExecKernelNodeSetParams: CUresult {r}")
            seen[i] = (cmd, cmd.version)
        wp.capture_launch(graph)
        self.stats["graph"] += 1
