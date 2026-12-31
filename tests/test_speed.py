"""What keeps Python out of the frame: replayed launches, the frame as one graph, text drawn once, music from another process.
The FrameGraph tests need an NVIDIA card and are skipped without one."""

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from kor import launch as L
from kor.launch import FrameGraph, launch, staging, upload

wp.config.quiet = True
CUDA = wp.is_cuda_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="no NVIDIA card")
DEVS = ["cpu", pytest.param("cuda:0", marks=needs_cuda)]


@wp.struct
class Inner:
    k: float
    v: wp.vec3


@wp.struct
class Outer:
    a: wp.array(dtype=float)
    n: int
    inner: Inner


@wp.kernel
def k_struct(out: wp.array(dtype=float), s: Outer):
    out[wp.tid()] = s.a[0] + float(s.n) + s.inner.k + s.inner.v[2]


@wp.kernel
def k_set(out: wp.array(dtype=float), v: float):
    out[wp.tid()] = v


@wp.kernel
def k_add(out: wp.array(dtype=float), src: wp.array(dtype=float), k: float):
    i = wp.tid()
    out[i] = out[i] * 10.0 + src[i] * k


@wp.kernel
def k_vec(out: wp.array(dtype=float), v: wp.vec3):
    out[wp.tid()] = v[0] + v[1] + v[2]


@wp.kernel
def k_dawdle(out: wp.array(dtype=float), n: int):
    x = float(0.5)
    for _ in range(n):
        x = wp.sin(x) + 0.5
    out[wp.tid()] = x


class Owner:
    pass


def arr(n, dev, v=0.0):
    return wp.full(n, v, dtype=float, device=dev)


def frames(dev, graph):
    """The same `with`, whether or not there is a graph."""
    return FrameGraph(wp.get_device(dev), enabled=graph)


# ── launch() ──
@pytest.mark.parametrize("graph", [False, pytest.param(True, marks=needs_cuda)])
def test_a_struct_is_packed_again_exactly_when_its_contents_changed(graph):
    dev = "cuda:0" if graph else "cpu"
    g, o, out = frames(dev, graph), Owner(), arr(4, dev)
    s = Outer()
    s.a, s.n = arr(1, dev, 100.0), 1

    def frame():
        with g:
            launch(o, k_struct, dim=4, inputs=[out, s], device=dev)
            for q in range(3):                                # enough launches for a graph
                launch(o, k_set, dim=1, inputs=[arr(1, dev), float(q)], device=dev)
        return float(out.numpy()[0]), next(e[0].version for k, e in o._cmds.items() if k[0] is k_struct)

    assert frame() == (101.0, 0)
    assert frame() == (101.0, 0)                              # nothing changed: nothing packed
    s.n = 2
    assert frame() == (102.0, 1)
    s.inner.k = 0.5                                           # nested, in place
    assert frame() == (102.5, 2)
    s.inner.v = wp.vec3(0.0, 0.0, 4.0)
    assert frame() == (106.5, 3)
    s.a = arr(1, dev, 200.0)
    assert frame() == (206.5, 4)
    t = Outer()                                               # another object with the same contents
    t.a, t.n, t.inner.k, t.inner.v = s.a, 2, 0.5, wp.vec3(0.0, 0.0, 4.0)
    s = t
    assert frame() == (206.5, 4)
    assert g.enabled == graph


def test_arguments_are_copied_when_launched_and_compared_by_value():
    o, out, v = Owner(), arr(1, "cpu"), wp.vec3(1.0, 2.0, 3.0)
    def go(v):
        launch(o, k_vec, dim=1, inputs=[out, v], device="cpu")
        return out.numpy()[0], next(iter(o._cmds.values()))[0].version
    assert go(v) == (6.0, 0) and go(wp.vec3(1.0, 2.0, 3.0)) == (6.0, 0)
    v[0] = 5.0                                                # the vector that was passed first, changed in place
    assert go(v) == (10.0, 1) and go(v) == (10.0, 1)
    o = Owner()
    def num(x):
        launch(o, k_set, dim=1, inputs=[out, x], device="cpu")
        return out.numpy()[0], next(iter(o._cmds.values()))[0].version
    assert num(1.5) == (1.5, 0) and num(np.float32(2.5)) == (2.5, 1) and num(np.float32(2.5)) == (2.5, 1)
    assert num(3)[0] == 3.0


@needs_cuda
def test_a_waiting_launch_keeps_the_values_it_was_given():
    g, o, dev = FrameGraph(wp.get_device("cuda:0")), Owner(), "cuda:0"
    outs, s, v = [arr(1, dev) for _ in range(6)], Outer(), wp.vec3()
    s.a = arr(1, dev, 1.0)
    for f in range(3):
        with g:
            for i in range(3):
                s.n, v[0] = 10 * i + f, float(i + f)
                launch(o, k_struct, dim=1, inputs=[outs[i], s], device=dev)
                launch(o, k_vec, dim=1, inputs=[outs[3 + i], v], device=dev)
        assert [float(a.numpy()[0]) for a in outs] == [1 + f, 11 + f, 21 + f, f, f + 1, f + 2]
    assert g.enabled and g.stats["graph"] == 3 and g.stats["direct"] == 0


# ── upload() ──
@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("graph", [False, True])
def test_upload_twice_in_one_frame_keeps_its_order(dev, graph):
    g, o, src, out = frames(dev, graph), Owner(), arr(8, dev), arr(8, dev)
    host = np.zeros(8, np.float32)
    for f in range(30):                                       # more frames than the ring has slots
        with g:
            launch(o, k_set, dim=8, inputs=[out, 0.0], device=dev)
            for k in (1, 2, 3):
                host[:] = np.arange(8) + k + f
                upload(o, src, host)
                launch(o, k_add, dim=8, inputs=[out, src, 1.0], device=dev)
            host[:] = -1                                      # ours to change at once
        a = np.arange(8) + f
        assert np.allclose(out.numpy(), (a + 1) * 100 + (a + 2) * 10 + (a + 3)), f
    upload(o, src, np.full(8, 7.0, np.float32), count=2)
    assert src.numpy()[:3].tolist() == [7.0, 7.0, 34.0]
    assert g.stats["captures"] <= 1


@pytest.mark.parametrize("dev", DEVS)
def test_upload_means_the_same_on_every_device(dev):
    o, a = Owner(), arr(6, dev)
    for data in (np.arange(4), np.arange(4, dtype=np.int32), np.arange(4.0), [0, 1, 2, 3], np.arange(8.0)[::2] / 2):
        a.fill_(9.0)
        upload(o, a, data)                                    # numbers of any type, not their bytes
        assert a.numpy().tolist() == [0.0, 1.0, 2.0, 3.0, 9.0, 9.0]
    b = wp.zeros((3, 2), dtype=wp.vec3, device=dev)
    upload(o, b, np.arange(12.0).reshape(2, 2, 3))
    assert b.numpy().ravel().tolist() == [*range(12)] + [0.0] * 6
    for bad in (np.zeros(7), np.zeros((4, 2))):
        with pytest.raises(ValueError):
            upload(o, a, bad)
    with pytest.raises(ValueError):
        upload(o, a, np.zeros(3), count=5)
    with pytest.raises(ValueError):                           # (fine on the CPU, impossible on the GPU: refused on both)
        upload(o, wp.zeros(8, dtype=wp.uint8, device=dev), np.zeros(8, np.uint8))


@needs_cuda
def test_upload_does_not_pile_up_memory():
    dev = "cuda:0"
    g, o, a, b = FrameGraph(wp.get_device(dev)), Owner(), arr(1000, dev), arr(1000, dev)
    for f in range(40):                                       # a new slice object every time, of any size and place
        lo, hi = 7 * f, 7 * f + 1 + f
        with g:
            upload(o, a[lo:hi], np.full(hi - lo, f + 1.0))
            for _ in range(3):
                launch(o, k_add, dim=1000, inputs=[b, a, 0.0], device=dev)
        x = a.numpy()
        assert (x[lo:hi] == f + 1).all() and (x[hi:] == 0).all()
    assert len(o._rings) == 1
    for f in range(20):                                       # an array that is made anew, bigger every time
        with g:
            upload(o, arr(1000 * f + 1000, dev), np.zeros(1000))         # nobody else holds this one
            c = arr(1000 * f + 1000, dev)
            upload(o, c, np.full(1000 * f + 1000, f))
            launch(o, k_add, dim=1000, inputs=[b, c, 1.0], device=dev)
        assert (c.numpy() == f).all()
    assert len(o._rings) <= 5                                 # (those that something still holds, not 41)
    big = arr(1 << 18, dev)
    for n in (10, 1 << 17, 100, 1 << 18):                     # outgrows what it had
        with g:
            for k in range(3):
                upload(o, big, np.full(n, n + k))
        assert (big.numpy()[:n] == n + 2).all()


@needs_cuda
@pytest.mark.parametrize("graph", [False, True])
def test_upload_waits_before_it_writes_over_what_was_not_read_yet(graph):
    dev = "cuda:0"
    g, o, a, b, slow = frames(dev, graph), Owner(), arr(4, dev), arr(4, dev), arr(1, dev)
    upload(o, a, np.zeros(4))                                 # (everything loaded and made)
    launch(o, k_add, dim=4, inputs=[b, a, 1.0], device=dev)
    launch(o, k_dawdle, dim=1, inputs=[slow, 10], device=dev)
    wp.synchronize_device(dev)
    b.zero_()
    launch(o, k_dawdle, dim=1, inputs=[slow, 2_000_000], device=dev)     # keeps it busy for ~100 ms
    t = time.perf_counter()
    with g:
        for f in range(20):
            upload(o, a, np.full(4, float(f % 3)))
            launch(o, k_add, dim=4, inputs=[b, a, 1.0], device=dev)
            if f == 5:
                assert time.perf_counter() - t < 0.05         # as long as there is room it doesn't wait
    want = np.float32(0)
    for f in range(20):
        want = want * np.float32(10) + np.float32(f % 3)
    assert np.allclose(b.numpy(), want, rtol=1e-5)


@needs_cuda
def test_many_uploads_without_a_sync():
    o, a, b = Owner(), wp.zeros(1 << 16, dtype=float, device="cuda:0"), wp.zeros(1 << 16, dtype=float, device="cuda:0")
    want = np.zeros(1 << 16, np.float64)
    for f in range(100):                                      # no sync at all in between
        upload(o, a, np.full(1 << 16, f, np.float32))
        launch(o, k_add, dim=1 << 16, inputs=[b, a, 1.0], device="cuda:0")
        want = np.float32(want * 10 + f)
        if f % 30 == 29:
            assert np.allclose(b.numpy(), want, rtol=1e-4)
            b.zero_()
            want *= 0


# ── the frame as one graph ──
@needs_cuda
def test_work_that_cannot_wait_submits_what_is_before_it():
    dev = "cuda:0"
    g, o = FrameGraph(wp.get_device(dev)), Owner()
    out, src, other = arr(4, dev), arr(4, dev), arr(4, dev)
    seen = []

    def frame(f):
        with g:
            launch(o, k_set, dim=4, inputs=[out, 0.0], device=dev)
            for k in (1.0, 2.0):
                src.assign(np.full(4, k + f, np.float32))      # a copy, at once: must not overtake the launch before
                launch(o, k_add, dim=4, inputs=[out, src[:], 1.0], device=dev)
            seen.append(float(out.numpy()[0]))                # a readback in the middle
            wp.launch(k_set, dim=2, inputs=[out, 5.0], device=dev)     # a launch of Warp's own
            launch(o, k_add, dim=4, inputs=[out, src, 1.0], device=dev)
            out.fill_(9.0)
            launch(o, k_add, dim=4, inputs=[out, src, 0.0], device=dev)
            with wp.ScopedCapture(device=dev) as cap:         # and a graph of the app's own
                launch(o, k_set, dim=4, inputs=[other, 3.0], device=dev)
            assert (other.numpy() != 3.0).all() or f
            wp.capture_launch(cap.graph)
    for f in range(4):
        frame(f)
        assert seen[-1] == (1 + f) * 10 + 2 + f
        assert (out.numpy() == 90.0).all() and (other.numpy() == 3.0).all()
    assert g.enabled


@needs_cuda
def test_staging_submits_only_for_arrays_that_are_waited_for():
    dev = "cuda:0"
    g, o, a, b, inside = FrameGraph(wp.get_device(dev)), Owner(), arr(8, dev), arr(8, dev), Outer()
    inside.a = b
    with g:
        for _ in range(4):
            launch(o, k_set, dim=8, inputs=[a, 1.0], device=dev)
        staging(b)
        assert len(g.calls) == 4
        staging(b, a[2:4])                                    # a slice is the same memory
        assert not g.calls and g.stats["graph"] == 1
        launch(o, k_struct, dim=1, inputs=[a, inside], device=dev)
        staging(b)                                            # used through a struct
        assert not g.calls
    staging(a)                                                # outside a frame: nothing to do


@needs_cuda
def test_what_warp_builds_from_arrays_sees_the_launches_before_it():
    dev = "cuda:0"
    g, o, a, at = FrameGraph(wp.get_device(dev)), Owner(), arr(8, dev), wp.array([1, 3], dtype=int, device=dev)
    lo, hi = (wp.zeros(8, dtype=wp.vec3, device=dev) for _ in range(2))
    with g:
        launch(o, k_set, dim=8, inputs=[a, 2.0], device=dev)
        wp.Bvh(lo, hi)
        assert not g.calls
        launch(o, k_set, dim=8, inputs=[a, 3.0], device=dev)
        assert wp.indexedarray(a, [at]).numpy().tolist() == [3.0, 3.0]
        launch(o, k_set, dim=8, inputs=[a, 4.0], device=dev)
        c = wp.zeros(2, dtype=float, device=dev)
        wp.copy(c, wp.indexedarray(a, [at]))
    assert c.numpy().tolist() == [4.0, 4.0]


@needs_cuda
def test_another_threads_launches_do_not_wait_for_the_frame():
    dev = "cuda:0"
    g, o, theirs, a, b, saw = FrameGraph(wp.get_device(dev)), Owner(), Owner(), arr(4, dev), arr(4, dev), []

    def work():                                               # say, a worker that prepares the next scene
        launch(theirs, k_set, dim=4, inputs=[b, 7.0], device=dev)
        L.flush(), staging(a)                                 # nor does it submit what isn't its own
        saw.append(b.numpy()[0])
    with g:
        for _ in range(4):
            launch(o, k_set, dim=4, inputs=[a, 1.0], device=dev)
        t = threading.Thread(target=work)
        t.start(), t.join()
        assert len(g.calls) == 4
    assert saw == [7.0] and g.stats["graph"] == 1


@needs_cuda
def test_captures_that_fail_or_outlive_the_frame_leave_nothing_recording():
    dev = "cuda:0"
    g, o, a = FrameGraph(wp.get_device(dev)), Owner(), arr(4, dev)
    with g:
        with pytest.raises(Exception):
            wp.capture_begin(device=dev, no_such_option=1)
        launch(o, k_set, dim=4, inputs=[a, 1.0], device=dev)
        assert L._RECORDING is g and len(g.calls) == 1        # goes on as before
    with g:
        wp.capture_begin(device=dev)
    wp.capture_end(device=dev)
    assert L._RECORDING is None
    with wp.ScopedCapture(device=dev) as cap:                 # a whole frame inside a capture: plain launches
        with g:
            for v in (1.0, 2.0, 5.0):
                launch(o, k_set, dim=4, inputs=[a, v], device=dev)
    assert a.numpy()[0] == 1.0
    wp.capture_launch(cap.graph)
    assert a.numpy()[0] == 5.0


@needs_cuda
def test_owners_that_come_and_go_do_not_multiply_commands():
    dev, rng = "cuda:0", np.random.default_rng(0)
    g, os, a = FrameGraph(wp.get_device(dev)), [Owner() for _ in range(12)], arr(4, dev)
    for _ in range(40):
        with g:
            for i in rng.permutation(12)[:int(rng.integers(1, 13))]:
                launch(os[i], k_set, dim=4, inputs=[a, 1.0], device=dev)
    assert [len(o._cmds) for o in os] == [1] * 12


def test_a_size_may_be_any_kind_of_number_or_list():
    o, a, size = Owner(), arr(6, "cpu"), [2]
    def go(dim, v):
        launch(o, k_set, dim=dim, inputs=[a, v], device="cpu")
        return a.numpy().tolist()
    assert go(np.int64(3), 1.0) == [1, 1, 1, 0, 0, 0] and go(size, 2.0) == [2, 2, 1, 0, 0, 0]
    size[0] = 5                                               # the same list, changed in place
    assert go(size, 3.0) == [3, 3, 3, 3, 3, 0]


@needs_cuda
def test_copies_to_arrays_nobody_waits_for_do_not_split_the_frame():
    dev = "cuda:0"
    g, o, out, src = FrameGraph(wp.get_device(dev)), Owner(), arr(4, dev), arr(4, dev)
    for f in range(5):
        with g:
            for _ in range(4):
                launch(o, k_set, dim=4, inputs=[out, float(f)], device=dev)
            src.assign(np.full(4, float(f), np.float32))
            launch(o, k_add, dim=4, inputs=[out, src, 1.0], device=dev)
        assert (out.numpy() == 11.0 * f).all()
    assert g.stats == {"graph": 5, "direct": 0, "captures": 1}


@needs_cuda
def test_changing_sizes_kernels_and_counts_do_not_capture_again():
    dev, rng = "cuda:0", np.random.default_rng(3)
    g, o, n = FrameGraph(wp.get_device(dev)), Owner(), 3000
    out, src = arr(n, dev), arr(n, dev, 1.0)
    for f in range(60):
        want = np.zeros(n, np.float32)
        with g:
            launch(o, k_set, dim=n, inputs=[out, 0.0], device=dev)
            for q in range(int(rng.integers(2, 14))):
                m, k = int(rng.integers(0, n)), float(rng.integers(0, 3))
                if rng.random() < 0.5:
                    launch(o, k_set, dim=m, inputs=[out, k], device=dev)
                    want[:m] = k
                else:
                    launch(o, k_add, dim=m, inputs=[out, src, k], device=dev)
                    want[:m] = want[:m] * np.float32(10) + np.float32(k)
        assert np.allclose(out.numpy(), want, rtol=1e-5), f
    assert all(c.node.gridDimX * c.node.blockDimX >= c.bounds.size for c, *_ in o._cmds.values())     # (right, but slow, if not)
    assert g.enabled and g.stats["captures"] <= 3 and g.stats["graph"] >= 55


@needs_cuda
def test_a_graph_that_fails_falls_back_to_plain_launches(capsys):
    dev = "cuda:0"
    g, o, out = FrameGraph(wp.get_device(dev)), Owner(), arr(1, dev)

    def frame(k):
        with g:
            launch(o, k_set, dim=1, inputs=[out, k], device=dev)
            for _ in range(4):
                launch(o, k_add, dim=1, inputs=[out, out, 1.0], device=dev)
        return float(out.numpy()[0])
    assert frame(1.0) == 11.0 ** 4
    g.cu.launch = lambda *a: 999
    assert frame(2.0) == 2 * 11.0 ** 4 and not g.enabled
    assert "kor: CUDA graphs off" in capsys.readouterr().err
    assert frame(3.0) == 3 * 11.0 ** 4


@needs_cuda
def test_an_exception_in_a_frame_leaves_nothing_waiting():
    g, o, out = FrameGraph(wp.get_device("cuda:0")), Owner(), arr(1, "cuda:0")
    with pytest.raises(ZeroDivisionError):
        with g:
            launch(o, k_set, dim=1, inputs=[out, 1.0], device="cuda:0")
            1 / 0
    assert L._RECORDING is None and out.numpy()[0] == 1.0     # it happened, as it does without a graph
    launch(o, k_set, dim=1, inputs=[out, 2.0], device="cuda:0")
    assert out.numpy()[0] == 2.0


@wp.kernel
def k_fill(out: wp.array(dtype=float), v: float):
    out[wp.tid()] = v


@pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a second device")
def test_one_owner_can_launch_on_two_devices():
    owner, outs = SimpleNamespace(), {d: wp.zeros(8, dtype=float, device=d) for d in ("cpu", "cuda:0")}
    for v, d in enumerate(("cpu", "cuda:0", "cpu", "cuda:0"), 1):
        launch(owner, k_fill, dim=8, inputs=[outs[d], float(v)], device=d)
        assert (outs[d].numpy() == v).all()


@needs_cuda
def test_work_of_another_device_does_not_wait():
    g, o, out = FrameGraph(wp.get_device("cuda:0")), Owner(), arr(1, "cpu")
    with g:
        launch(o, k_set, dim=1, inputs=[out, 4.0], device="cpu")
        assert out.numpy()[0] == 4.0


# ── text ──
def sheet_with_font(dev="cpu", extra=()):
    from kor.font import add_font
    from kor.sprites import Sheet
    s = Sheet()
    for name, h in extra:                                     # moves the glyphs about in the atlas
        s.add(name, np.full((h, 30, 4), 255, np.uint8), (0, 0))
    add_font(s)
    return s.build(dev)


def hud(b, f, plain=False):
    """A HUD in which a little changes now and then. plain: glyph by glyph, as text() did before it remembered."""
    from kor import font
    def say(s, x, y, color=(1, 1, 1), align=0.0, scale=1, alpha=1.0, shadow=(0.05, 0.04, 0.07)):
        if plain:
            return font._draw(b, s, x, y, color, align, scale, alpha, shadow, "font")
        return font.text(b, s, x, y, color, align=align, scale=scale, alpha=alpha, shadow=shadow)
    b.begin((3 * (f // 6), 0))
    ws = [say(f"Wood {f // 3}", 60.5, 3, align=1.0), say("Night é", 32, 14.5, (1, 0.5, 0), align=0.5, scale=2),
          say("Night é", 32, 14.5, (0, 0.5, 1), align=0.5, scale=2, alpha=0.5, shadow=None)]
    b.rect(2, 40, 10 + f // 4, 3, (1, 0, 0))
    return ws + [say("list", 1, 30, [0, 1, 0])]               # a colour that can't be a key


@pytest.mark.parametrize("dev", DEVS)
def test_remembered_text_gives_the_same_pixels(dev):
    from kor.canvas import Canvas
    from kor.font import TextLayer
    from kor.sprites import SpriteBatch
    s, cvs = sheet_with_font(dev), [Canvas(64, 48, dev=dev) for _ in range(3)]
    bs = [SpriteBatch(s), SpriteBatch(s), TextLayer(s)]
    for f in range(14):
        ws = []
        for i, (cv, b) in enumerate(zip(cvs, bs)):
            cv.clear((0.1, 0.2, 0.01 * f))                    # what is behind it changes every frame
            ws.append(hud(b, f, plain=i == 0))
            b.flush(cv)
        a, b, c = (cv.color.numpy() for cv in cvs)
        assert a.max() > 0.9 and (a == b).all() and (a == c).all() and ws[0] == ws[1] == ws[2], f


def test_text_follows_the_sheet_and_the_batch():
    from kor.canvas import Canvas
    from kor.font import TextLayer, text
    from kor.sprites import SpriteBatch
    b, cv = TextLayer(sheet_with_font()), Canvas(64, 48, dev="cpu")
    def shot(b):
        cv.clear()
        b.begin()
        text(b, "Hi", 4, 4)
        b.flush(cv)
        return cv.color.numpy().copy(), cv.mask.numpy().copy()
    first, _ = shot(b)
    b.sheet = sheet_with_font(extra=[("big", 40)])            # the glyphs are elsewhere now
    assert b.sheet["font:H"] != sheet_with_font()["font:H"] and (shot(b)[0] == first).all()
    b.sheet.replace("huge", np.full((90, 30, 4), 255, np.uint8))
    b.sheet.build("cpu")                                      # and again, in the same sheet
    assert (shot(b)[0] == first).all()
    b.lit = 0.0
    assert shot(b)[1].max() == 0.0
    b.begin(); b.flush(cv)                                    # nothing in it: draws nothing …
    cv.clear(); b.begin(); b.flush(cv)
    assert cv.color.numpy().max() == 0
    assert (shot(b)[0] == first).all()                        # … and comes back
    for size in ((200, 100), (64, 48)):                       # a canvas of another size has other tiles
        cv, both = Canvas(*size, dev="cpu"), []
        for q in (b, SpriteBatch(b.sheet, lit=0.0)):
            cv.clear()
            q.begin()
            text(q, "Hi", 4, 4), text(q, "there", 150, 80)
            q.flush(cv)
            both.append(cv.color.numpy().copy())
        assert (both[0] == both[1]).all() and both[0].max() > 0.9


def test_unchanged_text_costs_no_python_per_glyph():
    from kor.canvas import Canvas
    from kor.font import TextLayer, text
    s, cv = sheet_with_font(), Canvas(64, 48, dev="cpu")
    b = TextLayer(s)
    host = None
    for f in range(4):
        b.begin()
        for y in range(4):
            text(b, "the same words", 0, 10 * y)
        b.flush(cv)
        if f == 0:
            host = b.host
            b.host = None                                     # packing the rows again would fail now
    assert host is not None and len(b.rows) == 4 * 2 * 12
    for i in range(3000):                                     # moving text doesn't pile up
        b.begin()
        text(b, "x", i, 0)
    assert len(b._runs) <= 1024


# ── effects ──
def test_a_flame_of_any_height_has_no_bar_above_it():
    from kor.fx import k_flame
    fx = wp.array([0.0, 1.0], dtype=float, device="cpu")
    fc = wp.array([wp.vec3(1, 0, 0), wp.vec3(1, 1, 0)], dtype=wp.vec3, device="cpu")
    for h in np.arange(3.0, 60.0, 0.31):
        out, w = wp.zeros((90, 80), dtype=wp.vec3, device="cpu"), float(0.7 * h)
        wp.launch(k_flame, dim=(int(np.ceil(1.25 * h)) + 4, int(np.ceil(1.5 * w))), device="cpu",
                  inputs=[out, 40.0, 88.0, w, float(h), float(h), 3, 90, 80, fx, fc, 5])
        lit = (out.numpy()[..., 0] > 0)[:88][::-1]            # row 0: the base
        v = (np.arange(88) + 0.5) / h
        assert lit[: max(1, int(h / 3))].any() and not lit[v >= 1.25].any(), h
        assert lit[v > 1.16].sum(1).max(initial=0) <= 4, h


# ── the app's frame ──
class Busy:
    """A game that uses everything a frame has, and the same batch, particles and lights twice."""

    def load(self, app):
        from kor.particles import Particles
        from kor.sprites import SpriteBatch
        self.app, dev = app, app.canvas.dev
        self.sheet = sheet_with_font(dev, extra=[("box", 12)])
        self.b, self.n = SpriteBatch(self.sheet), 0
        self.p, self.glow = Particles(256, seed=1), Particles(256, glow=True, seed=2)
        self.fx = wp.array([0.0, 1.0], dtype=float, device=dev)
        self.fc = wp.array([wp.vec3(1, 0, 0), wp.vec3(1, 1, 0)], dtype=wp.vec3, device=dev)

    def update(self, dt):
        self.n += 1
        self.p.emit(self.n % 5, 40, 20, gravity=90, color=(0.2, 0.9, 0.5), size=2)
        self.glow.emit(self.n % 3, 60, 40, color=(0.4, 0.2, 0.1))
        self.p.update(dt)
        self.glow.update(dt)

    def draw(self, cv, alpha):
        from kor.font import text
        from kor.fx import k_flame
        n = self.n
        cv.clear((0.3, 0.3, 0.4), 1.0)
        for k in range(2):
            self.b.begin((n // 7, 0))
            for i in range(3 + n % 4):
                self.b.draw("box", 10 * i + n + 20 * k, 10 + 25 * k, angle=0.1 * n, tint=(1, 0.5 * k, 0.2 * i), alpha=0.7)
            self.b.flush(cv)
            self.p.flush(cv, (3 * k, 0))
            cv.light((0.5, 0.5, 0.6), [(30 + 40 * k, 30, 25 + n % 9, 1, 0.8, 0.4)] * (1 + k))
        for k in range(n % 3):                                # comes and goes, in every size
            h = 12.0 + (n * 0.83) % 9 + k
            launch(self, k_flame, dim=(int(np.ceil(1.25 * h)), int(np.ceil(1.5 * h))), device=cv.dev,
                   inputs=[cv.color, 30.0 + 30 * k, 70.0, h, h, 0.05 * n, k, cv.H, cv.W, self.fx, self.fc, 5])
        self.glow.flush(cv)
        self.b.begin()
        text(self.b, f"tick {n // 4}", 4, 4)
        self.b.flush(cv)

    def close(self):
        pass


@needs_cuda
def test_a_frame_as_one_graph_has_the_same_pixels():
    from kor.app import App
    out = []
    for graphs in (True, False):
        app, g = App(canvas=(128, 80), dev="cuda:0", graphs=graphs), Busy()
        pix, shots = wp.zeros(200 * 125, dtype=wp.uint32, device="cuda:0"), []
        for _ in range(40):
            app.headless(g, 1, draw=False)
            app.picture(g, 1.0, pix, 200, 125)
            shots.append(pix.numpy().copy())
        out.append(shots)
        if graphs:
            assert app.graph.enabled and app.graph.stats["graph"] == 40 and app.graph.stats["captures"] <= 2, app.graph.stats
    assert all((a == b).all() for a, b in zip(*out)) and len({a.tobytes() for a in out[0]}) > 30


def test_the_app_draws_on_any_canvas_like_thing():
    from kor.app import App, Game
    seen = []

    class Stage:
        W, H, dev = 8, 4, wp.get_device("cpu")

        def present(self, pix, w, h):
            seen.append((pix, w, h))

    class G(Game):
        def draw(self, canvas, alpha):
            seen.append((canvas, alpha))
    st, g = Stage(), G()
    app = App(canvas=st)
    assert app.headless(g, 1) is st
    app.picture(g, 0.5, "pix", 16, 8)
    assert seen == [(st, 1.0), (st, 0.5), ("pix", 16, 8)]


# ── music from another process ──
class Bars:
    """Bars of different lengths, some longer than any before; the samples count up."""

    LEN = (5000, 100, 30000, 20000, 90000, 7)

    def __init__(self):
        self.k = self.pos = 0

    def restart_at(self, pos):
        self.pos = pos

    def next_bar(self):
        n = self.LEN[self.k % len(self.LEN)]
        a = (np.arange(2 * n) + self.k).reshape(n, 2).astype(np.float64)      # (not float32, to be converted)
        info = {"start": self.pos, "length": n, "kicks": [self.pos + 1]}
        self.k, self.pos = self.k + 1, self.pos + n
        return a, info


def test_bars_come_back_whole_through_shared_memory():
    from multiprocessing.shared_memory import SharedMemory

    from kor.sound import RemoteComposer
    r, b, got = RemoteComposer(factory=Bars, args=()), Bars(), []
    try:
        for k in range(13):
            if k == 5:
                r.restart_at(12345), b.restart_at(12345)
            got.append((r.next_bar(), b.next_bar()))
        for (a, i), (want, j) in got:                         # still theirs after the next ones came
            assert a.dtype == np.float32 and (a == want.astype(np.float32)).all() and i == j
        name = r.block.name
    finally:
        r.close()
    r.proc.join(10)                                           # (a busy machine may take longer than close() waits)
    assert not r.proc.is_alive() and r.next_bar()[0].max() == 0      # closed: silence
    with pytest.raises(FileNotFoundError):
        SharedMemory(name)


def test_mixing_adds_up():
    from kor.music.core import SR
    from kor.sound import Mixer, Sound

    class Tone:
        pos = 0

        def next_bar(self):
            self.pos += SR
            return np.full((SR, 2), 0.25, np.float32), {"start": self.pos - SR, "length": SR}
    m = Mixer(sfx=0.5, music=0.8)
    m.running = True
    m.add_deck("a", Tone())
    end = time.monotonic() + 10
    while not m.decks["a"].engine.ready() and time.monotonic() < end:
        time.sleep(0.01)
    m.play_music("a", fade=0.001)
    m.pull(1000)
    m.play(Sound(np.full((300, 2), (0.2, 0.4))))
    x = m.pull(400)
    assert np.allclose(x[:300], 0.25 * 0.8 + 0.5 * np.array([0.2, 0.4]), atol=1e-6) and np.allclose(x[300:], 0.2, atol=1e-6)
    m.music = 0.0                                             # glides over one pull, then is gone
    y = m.pull(400)
    assert np.isclose(y[0, 0], 0.2, atol=1e-6) and abs(y[-1, 0]) < 1e-6 and m.pull(100).max() == 0
    m.play(Sound(np.full(100, 5.0)))
    assert 0.9 < m.pull(100).max() <= 1.0
    m.close()


# ── particles ──
@pytest.mark.parametrize("glow", [False, True])
def test_particles_follow_the_camera_and_every_change(glow):
    from kor.canvas import Canvas
    from kor.particles import Particles
    cv, p = Canvas(64, 48, dev="cpu"), Particles(8, glow=glow)

    def at(cam=(0, 0)):
        cv.clear()
        p.flush(cv, cam)
        ys, xs = np.nonzero(cv.color.numpy().sum(2))
        return sorted(zip(xs.tolist(), ys.tolist()))
    assert at() == []
    p.emit(1, 20.5, 10.5, speed=(60, 60), angle=(0, 0), life=(0.1, 0.1), jitter=0)
    assert at() == [(20, 10)] and at((3.7, -2.0)) == [(17, 12)]       # a camera counts whole pixels
    p.update(1 / 60)
    assert at() == [(21, 10)] and at() == [(21, 10)]
    p.emit(1, 5.0, 40.0, speed=(0, 0), life=(9, 9))
    assert at() == [(5, 40), (21, 10)]
    p.pos[0] = 30.5, 30.5
    p.dirty = True
    assert at() == [(5, 40), (30, 30)]
    for _ in range(6):
        p.update(1 / 60)
    assert at() == [(5, 40)] and p.alive == 1
    p.life[:] = 0
    p.dirty = True
    assert at() == []


def test_particles_are_sent_once_and_fit_any_canvas(monkeypatch):
    from kor import particles as P
    from kor.canvas import Canvas
    sent, real = [], P.upload
    monkeypatch.setattr(P, "upload", lambda *a: (sent.append(1), real(*a)))
    p = P.Particles(8)
    p.emit(1, 30, 20, speed=(0, 0))
    for size in ((16, 12), (64, 48), (16, 12), (64, 48)):     # the id buffer has the size of the canvas
        cv = Canvas(*size, dev="cpu")
        p.flush(cv, (25, 15))
        assert np.argwhere(cv.color.numpy().sum(2) > 0).tolist() == [[5, 5]]
    assert len(sent) == 1
    p.pos[0] = np.nextafter(np.float32(6), np.float32(0)), 3  # just left of a pixel's edge, seen from afar
    p.dirty = True
    cv = Canvas(64, 48, dev="cpu")
    p.flush(cv, (-16, 0))
    assert np.argwhere(cv.color.numpy().sum(2) > 0).tolist() == [[3, 21]] and len(sent) == 2


def test_drag_slows_and_follows_dt():
    from kor.particles import Particles
    p = Particles(4)
    p.emit(1, 0, 0, speed=(100, 100), angle=(0, 0), life=(9, 9), drag=2.0)
    p.update(0.1)
    p.update(0.1)
    p.update(0.2)
    assert np.isclose(p.vel[0, 0], 100 * np.exp(-0.8), rtol=1e-5)
    p.emit(1, 0, 0, speed=(100, 100), angle=(0, 0), life=(9, 9), drag=0.0)      # drag changed: worked out again
    p.update(0.2)
    assert np.isclose(p.vel[1, 0], 100) and np.isclose(p.vel[0, 0], 100 * np.exp(-1.2), rtol=1e-5)
    p.drag[1] = 5.0                                           # written by hand
    p.update(0.2)
    assert np.isclose(p.vel[1, 0], 100 * np.exp(-1.0), rtol=1e-5)


# ── tools/bench.py ──
def test_bench_reports_scenes_and_fails_over_budget(tmp_path, capsys, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools"))
    import bench
    (tmp_path / "mine.py").write_text("""
from bench import scene
from kor.canvas import Canvas
@scene("mine", python=50, gpu=50, frame=500)
def mine(dev):
    cv = Canvas(16, 9, dev)
    return cv, lambda i: cv.clear((0.1, 0.2, 0.3))
@scene("too slow", python=0, frame=500)
def slow(dev):
    return mine(dev)
@scene("later")
def later(dev):
    import kor.not_there
@scene("broken")
def broken(dev):
    from kor.launch import not_there
""")
    opts = ["--load", str(tmp_path / "mine.py"), "--dev", "cpu", "--frames", "5", "--rounds", "1"]
    assert bench.main(["mine", "later", *opts]) == 0
    assert bench.main(["mine", "too slow", *opts]) == 1
    out = capsys.readouterr().out
    assert "OVER: python" in out and "skipped" in out
    with pytest.raises(ImportError):                          # broken isn't within budget
        bench.main(["broken", *opts])
    with pytest.raises(SystemExit):
        bench.main(["nonsense"])
