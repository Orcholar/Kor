"""kor.actors and the materials of a Sheet, on Warp's CPU device."""

import numpy as np
import pytest

from kor.actors import EPOCH, ActorBatch, Actors
from kor.anim import Clip
from kor.canvas import Canvas
from kor.gbuffer import GBuffer, to_linear
from kor.sprites import Sheet, SpriteBatch, auto_normal
from kor.wind import Wind

W, H = 72, 52                                                # not whole tiles, on purpose
RED, GREEN, BLUE = (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)
FIELDS = ("albedo", "lit", "normal", "gloss", "emit", "solid", "far")


def solid(h, w, c):
    a = np.zeros((h, w, 4), np.uint8)
    a[:] = c
    return a


@pytest.fixture
def g():
    return GBuffer(W, H, "cpu")


@pytest.fixture(scope="module")
def sheet():
    s = Sheet()
    for name, c in (("red", RED), ("green", GREEN), ("blue", BLUE)):
        s.add(name, solid(4, 4, c), (0, 0))
    s.add("pole", solid(20, 3, RED), (1.5, 20))
    return s.build("cpu")


@pytest.fixture(scope="module")
def rich():
    """Random pictures with everything a sheet can hold."""
    s, rng = Sheet(), np.random.default_rng(3)
    for k in range(6):
        h, w = rng.integers(3, 19, 2)
        a = rng.integers(0, 256, (h, w, 4), np.uint8)
        a[..., 3] = rng.choice([0, 90, 255], (h, w))
        n = rng.uniform(-0.7, 0.7, (h, w, 2))
        s.add(f"p{k}", a, (float(rng.integers(0, w)), float(rng.integers(0, h))), normal=n if k % 2 else None,
              glow=rng.integers(0, 256, (h, w, 4), np.uint8) if k % 3 == 0 else rng.random((h, w)) < 0.2 if k % 3 == 1 else None,
              gloss=rng.random((h, w)), solid=0.4 if k > 2 else None, glow_strength=2.5)
    return s.build("cpu")


def draw(a, g, t=0.0, camera=(0, 0), wind=None):
    g.wipe(albedo=(0.1, 0.2, 0.3), lit=0.25, far=0.75)
    a.flush(g, camera, t, wind)
    return {k: getattr(g.g, k).numpy().copy() for k in FIELDS}


def hue(p):
    return p["albedo"].argmax(-1)


def where(p, c):
    """(x0, y0, x1, y1) of the pixels that are of one plain colour."""
    y, x = np.nonzero((p["albedo"] == c).all(-1))
    return (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1) if len(x) else None


def reference(sheet, rows, camera, wind=None):
    """The same picture painted one sprite after the other over the whole canvas, back to front, in float64."""
    out = {k: np.zeros((H, W, *s)) for k, s in zip(FIELDS, ((3,), (), (2,), (), (3,), (), ()))}
    out["albedo"][:], out["lit"][:], out["far"][:] = (0.1, 0.2, 0.3), 0.25, 0.75
    colour, matter, glow = (x.numpy() for x in sheet.surfaces())
    for q in sorted(range(len(rows)), key=lambda q: (rows[q]["z"], q)):
        r = rows[q]
        reg, c, s = sheet[r["clip"]], np.cos(r["angle"]), np.sin(r["angle"])
        x, y = r["x"] - camera[0], r["y"] - camera[1]
        if not r["angle"]:
            x, y = np.floor(x + 0.5), np.floor(y + 0.5)
        dx, dy = np.meshgrid(np.arange(W) + 0.5 - x, np.arange(H) + 0.5 - y)
        if wind is not None:
            dx -= np.floor(r["sway"] * wind.at(r["x"]) * (dy / (reg.h * r["sy"])) ** 2 + 0.5)
        sx = -r["sx"] if r["flip"] else r["sx"]
        u, v = (c * dx + s * dy) / sx + reg.ox, (c * dy - s * dx) / r["sy"] + reg.oy
        m = (u >= 0) & (v >= 0) & (u < reg.w) & (v < reg.h)
        at = reg.v + v[m].astype(int), reg.u + u[m].astype(int)
        tx, mt, gl, f = colour[at], matter[at], glow[at][:, :3], r["flash"]
        a = tx[:, 3] * r["alpha"]
        nx, ny = mt[:, 0] * np.sign(sx), mt[:, 1]
        for k, val in dict(albedo=tx[:, :3] * r["tint"] * (1 - f) + f, lit=r["lit"] * (1 - f), gloss=mt[:, 2], solid=mt[:, 3],
                           normal=np.stack([c * nx - s * ny, s * nx + c * ny], -1), far=r["far"],
                           emit=gl * r["tint"] * r["glow"] * (1 - f)).items():
            b = a if out[k].ndim == 2 else a[:, None]
            out[k][m] = out[k][m] * (1 - b) + val * b
    return out


@pytest.mark.parametrize("case", ["plain", "sway", "turned"])
def test_every_surface_is_what_painting_back_to_front_gives(g, rich, case):
    rng, n = np.random.default_rng(1), 90
    wind = Wind(steady=0.8) if case == "sway" else None
    rows = [dict(clip=f"p{rng.integers(6)}", x=rng.uniform(80, 170), y=rng.uniform(-60, 10), z=float(rng.integers(-2, 3)),
                 flip=bool(rng.integers(2)), sx=float(rng.integers(1, 3)), sy=float(rng.integers(1, 3)),
                 angle=rng.uniform(-3, 3) if case == "turned" else 0.0, sway=rng.uniform(-9, 9),
                 tint=rng.uniform(0.5, 1.5, 3), alpha=rng.choice([1.0, 0.6]), flash=rng.choice([0.0, 0.4]),
                 lit=rng.random(), far=rng.random(), glow=rng.random()) for _ in range(n)]
    a = Actors(rich, 100)
    for r in rows[:5]:
        a.add(**r)
    a.add(**{k: [r[k] for r in rows[5:]] for k in rows[0]})   # one by one or many at once: the same
    got, want = draw(a, g, camera=(88.9, -48.2), wind=wind), reference(rich, rows, (88, -49), wind)
    for k in FIELDS:                                         # (turned: a texel's edge may fall to either side of a pixel)
        assert (np.abs(got[k] - want[k]) > 2e-3).mean() < (0.002 if case == "turned" else 1e-9), k


def test_order_is_z_then_age_and_changes_when_told(g, sheet):
    a = Actors(sheet, 8)
    r, b, c = (a.add(k, 2, 2) for k in ("red", "green", "blue"))
    assert hue(draw(a, g))[3, 3] == 2                         # the last one added is in front
    a.set(r, z=1)
    assert hue(draw(a, g))[3, 3] == 0
    a.set([b, c], z=[0, -5])
    a.set(r, z=-10)
    assert hue(draw(a, g))[3, 3] == 1
    a.remove(b)
    assert hue(draw(a, g))[3, 3] == 2


def test_order_after_much_coming_and_going_is_that_of_a_fresh_sort(g, sheet):
    a, rng = Actors(sheet, 400), np.random.default_rng(0)
    a.add("red", n=390, z=rng.integers(-3, 4, 390))
    for step in range(30):
        alive = np.flatnonzero(a.live[:-1])
        a.remove(rng.choice(alive, 9, replace=False))
        a.add("red", n=int(rng.integers(1, 14)), z=rng.uniform(-3, 4))
        if step % 3 == 0:
            alive = np.flatnonzero(a.live[:-1])
            a.set(rng.choice(alive, 150 if step % 2 else 5, replace=False), z=float(rng.integers(-3, 4)))
        if step % 5 == 4:                                    # everybody walks a little, or is somewhere else altogether
            alive = np.flatnonzero(a.live[:-1])
            a.set(alive, z=a.get(alive, "z") + rng.normal(0, 0.01, len(alive)) if step % 2 else rng.normal(0, 3, len(alive)))
        a.flush(g)
        alive = np.flatnonzero(a.live[:-1])
        assert a.ranked.tolist() == sorted(alive.tolist(), key=lambda i: (a.z[i], a.born[i]))
        assert a.cols.numpy()[0, :len(a)].tolist() == a.ranked.tolist()


def test_age_still_counts_after_billions_of_births(g, sheet):
    a = Actors(sheet, 8)
    a.add("red", 2, 2)
    a.births = 2 ** 31 - 1                                   # (as if so many had been added in the meantime)
    a.add("green", 2, 2)
    a.add("blue", 2, 2, z=-1)
    assert hue(draw(a, g))[3, 3] == 1 and a.births == 3      # counted afresh
    b = a.add("blue", 2, 2)
    assert hue(draw(a, g))[3, 3] == 2
    a.remove(b)
    assert hue(draw(a, g))[3, 3] == 1


def test_handles_stay_and_slots_are_used_again_clean(g, sheet):
    a = Actors(sheet, 3)
    h = [a.add("red", 10 * k, 0, alpha=0.5, flip=True, sway=3, z=2, vx=7) for k in range(3)]
    assert type(h[0]) is int and len(set(h)) == 3 and len(a) == 3
    a.remove(h[1])
    n = a.add("green", 10, 0)
    assert n == h[1] and [a.get(n, c) for c in ("alpha", "flip", "sway", "z", "vx")] == [1, 0, 0, 0, 0]
    assert (draw(a, g)["albedo"][:4, 10:14] == (0, 1, 0)).all() and a.get(h[2], "x") == 20
    a.remove(n)
    for bad in (lambda: a.remove(n), lambda: a.set(n, x=1), lambda: a.set(-1, x=1), lambda: a.set([0, 99], x=1)):
        with pytest.raises(KeyError):
            bad()
    a.clear()
    assert len(a) == 0 and where(draw(a, g), (1, 0, 0)) is None


def test_more_than_fit_are_counted_and_harmless(g, sheet):
    a = Actors(sheet, 4)
    h = a.add("red", np.arange(6) * 5.0, 0)
    assert a.dropped == 2 and len(a) == 4 and len(np.unique(h[:4])) == 4 and (h[4:] == 4).all()
    a.set(h, y=8.0)
    assert where(draw(a, g), (1, 0, 0)) == (0, 8, 19, 12)
    a.set(h[5], x=60.0)
    a.remove(h[4:])                                          # nobody: fine
    assert len(a) == 4 and where(draw(a, g), (1, 0, 0)) == (0, 8, 19, 12)
    a.remove(h)
    assert len(a) == 0 and len(a.add("red", n=4)) == 4 and a.dropped == 2


def test_wrong_arguments_change_nothing(sheet):
    a = Actors(sheet, 8)
    for kw, err in ((dict(clip="nobody"), KeyError), (dict(clip=5), KeyError), (dict(clip="red", colour=1), TypeError),
                    (dict(clip="red", x=[1, 2], y=[1, 2, 3]), ValueError), (dict(clip="red", x=[1, 2], n=3), ValueError),
                    (dict(clip="red", tint=(1, 2)), IndexError), (dict(clip="red", n=12, alpha="much"), ValueError),
                    (dict(clip="red", x=np.ones((2, 2))), ValueError)):
        with pytest.raises(err):
            a.add(**kw)
    assert len(a) == 0 and a.nfree == 8 and a.dropped == 0 and not a.live[:-1].any()
    h = a.add(np.array(["red", "green", "blue"], object))
    for f in (a.set, a.remove):                              # a mask would mean the actors 0 and 1
        with pytest.raises(TypeError):
            f(h == h[2])
    assert h.tolist() == [0, 1, 2] and len(a) == 3


def test_what_does_not_change_is_not_sent(g, sheet):
    a = Actors(sheet, 1000)
    h = a.add("red", np.arange(1000.0) % W, np.arange(1000.0) % H, vx=3.0)
    first = draw(a, g)
    assert a.sent > 0
    again = draw(a, g)
    assert a.sent == 0 and all((first[k] == again[k]).all() for k in FIELDS)
    draw(a, g, t=1.0)                                        # moving and animating is the device's work
    assert a.sent == 0
    a.set(h, x=0.0, y=0.0)
    draw(a, g)
    assert a.sent == 2001                                    # x and y as one block (a column has a slot more than actors)
    a.set(h[3], x=1.0)
    draw(a, g)
    assert a.sent == h[3] + 1
    assert np.array_equal(a.cols.numpy(), a.host)


def test_clips_show_each_frame_for_its_time(g, sheet):
    a = Actors(sheet, 8, {"walk": (["red", "green", "blue"], [0.1, 0.3, 0.2], True)})
    a.set_clips({"die": Clip(["red", "green"], [0.1, 0.1], loop=False)})
    a.add("walk", 0, 0, start=1.0)
    a.add("walk", 10, 0, start=1.0, rate=0.5)
    a.add("die", 20, 0, start=1.0)
    a.add("green", 30, 0)                                    # a single image is a clip too
    seen = {t: hue(draw(a, g, t))[0, [0, 10, 20, 30]].tolist() for t in (0.9, 1.05, 1.15, 1.35, 1.45, 1.65, 7.05)}
    assert seen == {0.9: [2, 2, 0, 1], 1.05: [0, 0, 0, 1], 1.15: [1, 0, 1, 1], 1.35: [1, 1, 1, 1], 1.45: [2, 1, 1, 1],
                    1.65: [0, 1, 1, 1], 7.05: [0, 0, 1, 1]}
    a.set_clips({"walk": (["blue"], 0.5, True)})             # loaded again: those who play it follow
    assert hue(draw(a, g, 1.05))[0, 0] == 2


def test_a_frame_begins_on_the_tick_the_host_says(sheet):
    """float32 seconds fall a little short of 0.1 now and then: the picture came a tick after its Animator's event."""
    g = GBuffer(4, 4, "cpu")
    for c in (Clip(["red", "green", "blue"], [0.1, 0.25, 0.05]), Clip(["red", "green"], [0.1, 0.1], loop=False)):
        a = Actors(sheet, 1, {"c": c})
        h = a.add("c")
        for first in (0, 137, 61000):
            a.set(h, start=first / 60)
            for tick in range(first, first + 50):
                a.flush(g, t=tick / 60)
                assert g.g.albedo.numpy()[0, 0].argmax() == c.index(tick / 60 - first / 60), (first, tick)


def test_an_animation_without_frames_shows_nothing(g):
    s = Sheet()
    s.add_anim("none", [])
    s.add("red", solid(4, 4, RED), (0, 0))
    a = Actors(s.build("cpu"), 4)
    a.add(["none", "red"], [0, 20], 0)
    assert where(draw(a, g), (1, 0, 0)) == (20, 0, 24, 4)


def test_clip_tables_refuse_nonsense(sheet):
    a = Actors(sheet, 1)
    for bad, err in ((([], [], True), ValueError), ((["red"], [0.0], True), ValueError), ((["nobody"], [1.0], True), KeyError),
                     ((["red", "green"], [1.0, 1.0, 1.0], True), ValueError),
                     ((["red", "red"], [np.nan, 1.0], True), ValueError), ((["red", "red"], [1.0, np.inf], True), ValueError)):
        with pytest.raises(err):
            a.set_clips({"good": (["red"], 1.0, True), "bad": bad})
    assert not a.clips                                       # all of them or none
    a.set_clips({"one": ("red", 1.0, True)})                 # one frame by its name, as in anim.Clip
    assert a.clips["one"][0] == ("red",)


def test_velocity_is_worked_out_on_the_device(g, sheet):
    a = Actors(sheet, 4)
    h = a.add("red", 10, 5, vx=20, vy=-10, since=2.0)
    assert where(draw(a, g, 2.2), (1, 0, 0)) == (14, 3, 18, 7)
    a.move(h, 0, 30, 2.2)                                    # turns where it is
    assert where(draw(a, g, 2.5), (1, 0, 0)) == (14, 12, 18, 16)
    assert np.allclose(a.where(h, 2.5), (14, 12))
    b = a.add("green", 0, 40, vx=10)                         # not told since when: from the last flush on
    assert where(draw(a, g, 3.5), (0, 1, 0)) == (10, 40, 14, 44) and a.get(b, "since") == 2.5


def test_as_smooth_after_a_day_as_in_the_first_second(g, sheet):
    a = Actors(sheet, 4, {"walk": (["red", "green", "blue"], [0.1, 0.3, 0.2], True),
                          "die": (["red", "blue"], [0.1, 0.1], False)})
    a.add(["walk", "die"], [0, 30], 0, start=0.05, since=0.0, vx=[0, 0.0001])
    late = round(86400 / 0.6) * 0.6
    draw(a, g, 0.0)
    for t in (EPOCH / 2, 3 * EPOCH, late):
        draw(a, g, t)
    seen = [hue(draw(a, g, late + 0.05 + dt))[0, 0] for dt in (0.099, 0.101, 0.399, 0.401, 0.599, 0.601)]
    row = np.flatnonzero(draw(a, g, late)["albedo"][0, 10:, 2] == 1) + 10  # it crept 8.64 pixels, and its clip has stayed over
    assert seen == [0, 1, 1, 2, 2, 0] and row.tolist() == [39, 40, 41, 42]


def test_the_wind_bends_rows_by_whole_pixels_more_towards_the_top(g, sheet):
    a, wind = Actors(sheet, 4), Wind(steady=1.0, gust=0.0)
    h = a.add("pole", 30, 40, sway=10)
    lean = float(wind.at(30.0)) * 10
    row = lambda p: [int(np.flatnonzero((p["albedo"][y] == (1, 0, 0)).all(-1))[0]) for y in range(20, 40)]
    p = draw(a, g, wind=wind)
    want = [29 + int(np.floor(lean * ((40 - y - 0.5) / 20) ** 2 + 0.5)) for y in range(20, 40)]
    assert row(p) == want and want[-1] == 29 and want[0] >= 37
    assert ((p["albedo"][20:40] == (1, 0, 0)).all(-1).sum(1) == 3).all()    # bent, not stretched
    assert row(draw(a, g)) == [29] * 20                      # no wind given
    a.set(h, sway=0)
    assert row(draw(a, g, wind=wind)) == [29] * 20


def test_only_what_is_seen_is_drawn_and_the_edges_are_right(g, sheet):
    a = Actors(sheet, 16)
    a.add("red", [-3, W - 1, 20, 20, -4, W, 1e9, np.nan], [10, 10, -3, H - 1, 30, 30, 0, 0])
    m = (draw(a, g)["albedo"] == (1, 0, 0)).all(-1)
    assert m.sum() == 16 and m[10:14, 0].all() and m[10:14, -1].all() and m[0, 20:24].all() and m[-1, 20:24].all()


def test_a_size_beyond_all_bounds_is_cut_off(g, sheet):
    a = Actors(sheet, 4)
    h = a.add("red", 20, 10)
    for big in (1e4, 3e9, 1e30):                             # (from 1e9 on, the tile numbers overflowed: the process died)
        a.set(h, scale=big)
        assert where(draw(a, g), (1, 0, 0)) == (20, 10, W, H)
    a.set(h, scale=1e4, flip=1)
    assert where(draw(a, g), (1, 0, 0)) == (0, 10, 20, H)


def test_two_canvases_take_turns(g, sheet):
    a, other = Actors(sheet, 40), GBuffer(150, 33, "cpu")
    a.add("red", 5, 5)
    a.add("green", 130, 20)
    first, bits = draw(a, g), a.bits
    for _ in range(2):
        assert where(draw(a, other), (1, 0, 0)) == (5, 5, 9, 9) and where(draw(a, other), (0, 1, 0)) == (130, 20, 134, 24)
        again = draw(a, g)
        assert all((first[k] == again[k]).all() for k in FIELDS) and a.bits is bits   # nothing made anew every frame
    for k in range(20):
        a.flush(GBuffer(16 * k + 1, 9, "cpu"))
    assert len(a.canvases) <= 4                              # and a window pulled about doesn't pile them up


def test_any_number_in_one_place(g, sheet):
    a = Actors(sheet, 3000)
    a.add("red", n=2999, x=5, y=5, alpha=0.001)
    a.add("green", 5, 5, z=-1)
    p = draw(a, g)["albedo"][6, 6]
    assert a.crowded() == 3000 and np.isclose(p[1], 0.999 ** 2999, atol=2e-3) and np.isclose(p[0], 1 - 0.999 ** 2999, atol=2e-3)
    a.clear()
    a.flush(g)
    assert a.crowded() == 0


# ── what a sheet can hold ──
def test_materials_are_made_only_when_used_and_do_not_touch_the_old_look(sheet):
    s = Sheet()
    s.add("plain", solid(4, 4, (200, 100, 50, 255)))
    s.build("cpu")
    colour, matter, glow = s.surfaces()
    r = s["plain"]
    assert matter is None and glow is None
    assert np.allclose(colour.numpy()[r.v, r.u], [*to_linear(np.array([200, 100, 50]) / 255), 1])
    pictures = []
    for kw in ({}, dict(normal="auto", glow=np.ones((4, 4), bool), gloss=1.0, solid=1.0)):
        s = Sheet()
        s.add("a", solid(4, 4, (200, 100, 50, 128)), (0, 0), **kw)
        s.build("cpu")
        cv, b = Canvas(16, 16, dev="cpu"), SpriteBatch(s)
        b.begin()
        b.draw("a", 3, 3)
        b.flush(cv)
        pictures.append(cv.color.numpy())
    assert pictures[0].any() and np.array_equal(*pictures)


def test_materials_arrive_as_given():
    nm = solid(2, 2, (255, 255, 128, 255))                   # a drawing program's: right, and up
    nm[1, 1] = 0                                             # not painted: flat
    glow = solid(2, 2, (0, 255, 100, 128))
    s = Sheet()
    s.add("a", solid(2, 2, RED), normal=nm, glow=glow, gloss=[[0, 0.5], [1, 0]], solid=0.25, glow_strength=3)
    s.add("b", solid(2, 2, RED), glow=np.array([[True, False], [False, False]]))
    s.build("cpu")
    _, m, e = (x.numpy() for x in s.surfaces())
    a, b = ((r.v, r.u) for r in (s["a"], s["b"]))
    assert np.allclose(m[a], (1, -1, 0, 0.25)) and np.allclose(m[a[0] + 1, a[1]], (1, -1, 1, 0.25))
    assert np.allclose(m[a[0] + 1, a[1] + 1], (0, 0, 0, 0.25)) and not m[b].any()
    assert np.allclose(e[a][:3], np.array([0, 1, to_linear(100 / 255)]) * 3 * 128 / 255)
    assert np.allclose(e[b][:3], (1, 0, 0)) and not e[b[0], b[1] + 1].any()


def test_wrong_materials_are_refused():
    s, a = Sheet(), solid(4, 6, RED)
    for kw in (dict(normal=np.zeros((6, 4, 2))), dict(normal="round"), dict(normal=np.zeros((4, 6, 2), int)),
               dict(glow=np.zeros((4, 6, 3), np.uint8)), dict(glow=np.zeros((4, 6))), dict(gloss=[1, 2]),
               dict(solid=np.zeros((6, 4)))):
        with pytest.raises(ValueError):
            s.add("x", a, **kw)
    assert "x" not in s.pending


def test_automatic_normals_face_outwards_at_the_edge():
    a = np.zeros((24, 24, 4), np.uint8)
    y, x = np.mgrid[:24, :24] - 11.5
    m = x * x + y * y < 100
    a[m] = (120, 120, 120, 255)
    n = auto_normal(a)
    assert n[12, 2, 0] < -0.4 and n[12, 21, 0] > 0.4 and n[2, 12, 1] < -0.4 and n[21, 12, 1] > 0.4
    assert np.linalg.norm(n, axis=-1).max() < 1 and np.abs(n[11:13, 11:13]).max() < 0.05 and not n[~m].any()
    assert np.allclose(n, -n[:, ::-1] * (1, -1), atol=1e-5)
    assert np.allclose(n, auto_normal(a, detail=0), atol=1e-4)   # one flat colour: no relief, at the outline neither
    a[8:12, 8:16, :3] = 220                                  # painted brighter: stands out
    d = auto_normal(a) - auto_normal(a, detail=0)
    assert d[8, 12, 1] < -0.05 and d[11, 12, 1] > 0.05 and d[10, 8, 0] < -0.05 and d[10, 15, 0] > 0.05


def test_a_sheet_built_again_moves_nobody(g):
    s = Sheet()
    s.add("a", solid(4, 4, RED), (0, 0))
    a = Actors(s.build("cpu"), 4)
    a.add("a", 6, 6)
    assert where(draw(a, g), (1, 0, 0)) == (6, 6, 10, 10)
    s.replace("a", solid(5, 3, GREEN), (0, 0))
    s.replace("big", solid(30, 30, BLUE), (0, 0))            # the first shelf: everything else moves
    s.build("cpu")
    p = draw(a, g)
    assert where(p, (0, 1, 0)) == (6, 6, 9, 11) and where(p, (0, 0, 1)) is None and where(p, (1, 0, 0)) is None


def test_what_was_replaced_is_seen_after_the_next_build_only(g):
    s = Sheet()
    s.add("a", solid(4, 4, RED), (0, 0))
    s.build("cpu")
    s.replace("a", solid(5, 3, GREEN), (0, 0))               # before anybody asked for the surfaces
    s.replace("b", solid(3, 3, BLUE), (0, 0))
    a = Actors(s, 4)
    a.add("a", 6, 6)
    assert where(draw(a, g), (1, 0, 0)) == (6, 6, 10, 10)
    s.build("cpu")
    assert where(draw(a, g), (0, 1, 0)) == (6, 6, 9, 11)


# ── told anew every frame ──
def test_a_batch_draws_what_actors_draw_in_the_order_given(g, rich):
    rng = np.random.default_rng(5)
    b, wind = ActorBatch(rich, 40), Wind(0.6)
    for n in (30, 7, 0, 40):                                   # fewer than last time: the rest must be gone
        a = Actors(rich, 40)
        b.begin()
        for _ in range(n):
            clip, (x, y) = f"p{rng.integers(6)}", rng.uniform(0, 60, 2)
            look = dict(flip=bool(rng.random() < 0.5), angle=float(rng.choice([0, 0.7])), alpha=float(rng.uniform(0.3, 1)),
                        flash=float(rng.choice([0, 0.5])), tint=tuple(rng.uniform(0.2, 1, 3)), lit=float(rng.random()),
                        far=float(rng.random()), sway=3.0, glow=0.5, scale=float(rng.choice([1, 1.5])))
            a.add(clip, x, y, **look)
            b.draw(clip, x, y, **look)
        want, got = draw(a, g, 3.0, (2, 1), wind), draw(b, g, 3.0, (2, 1), wind)
        assert all(np.array_equal(want[k], got[k]) for k in FIELDS), n


def test_a_batch_grows_and_keeps_time_for_hours(g, sheet):
    b, h = ActorBatch(sheet, 500, {"blink": (("red", "green"), (0.5, 0.5), True), "once": (("red", "green"), 0.5, False)}), 40000.0
    for n in (3, 200, 5):
        b.begin()
        for i in range(n):
            b.draw("red", 1000, 0)
        b.draw("blink", 10, 10, start=h + 0.1)
        b.draw("once", 30, 10)
        for t, color in ((0.2, (1, 0, 0)), (0.65, (0, 1, 0)), (1.2, (1, 0, 0))):
            p = draw(b, g, h + t)["albedo"]
            assert tuple(p[10, 10]) == color and tuple(p[10, 30]) == (0, 1, 0), (n, t)
        assert len(b) == n + 2 and b.dropped == 0


def test_a_batch_counts_what_it_has_no_room_for(g, sheet):
    b = ActorBatch(sheet, 3)
    for _ in range(5):
        b.draw("red", 0, 0)
    b.rect(1, 1, 0, 3, (1, 1, 1))                              # nothing
    draw(b, g)
    assert b.dropped == 2
    b.begin()
    b.rect(10, 10, 5, 3, (0, 1, 0), lit=0.0)
    p = draw(b, g)
    assert (p["albedo"][10:13, 10:15] == (0, 1, 0)).all() and (p["lit"] == 0).sum() == 15
