"""kor.stage and kor.backdrop, and the sun of kor.finish: on the CPU device, without a window."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp

from kor.actors import Actors
from kor.app import App, Game
from kor.backdrop import Fires, Land, Ridge, Sky
from kor.finish import Look
from kor.gbuffer import to_linear
from kor.particles import Particles
from kor.sprites import Sheet, SpriteBatch
from kor.stage import Stage

W, H = 64, 48
PLAIN = Sky(top=(0.1, 0.1, 0.1), mid=(0.1, 0.1, 0.1), low=(0.1, 0.1, 0.1), light=(0, 0, 0))


@pytest.fixture
def st():
    return Stage(W, H, "cpu")


def buf(stage, name):
    return getattr(stage.g.g, name).numpy()


def sheet():
    s = Sheet()
    s.add("box", np.full((6, 4, 4), 255, np.uint8), (2, 6), solid=1.0)
    return s.build("cpu")


# ── sky ──
def test_sky_goes_from_top_to_low_and_wipes_everything(st):
    st.begin(color=(5, 5, 5))
    buf(st, "emit")[:] = 3
    buf(st, "solid")[:] = 1
    st.sky(Sky(top=(1, 0, 0), mid=(0, 1, 0), low=(0, 0, 1), horizon=40.0, light=(0.1, 0.2, 0.3)))
    a = buf(st, "albedo")
    assert a[0, 5, 0] > 0.9 and a[24, 5, 1] > 0.9 and a[44, 5, 2] > 0.99
    assert (buf(st, "emit") == 0).all() and (buf(st, "solid") == 0).all() and (buf(st, "far") == 1).all()
    assert st.sky_light == (0.1, 0.2, 0.3)


def test_disc_stars_and_clouds_show_only_when_asked_for(st):
    st.begin()
    st.sky(PLAIN)
    plain = buf(st, "albedo").copy()
    assert np.ptp(plain) < 1e-6
    st.sky(replace(PLAIN, disc=(30.0, 20.0, 6.0), disc_color=(1, 1, 1)))
    d = buf(st, "albedo")[..., 0]
    assert d[20, 30] > 0.7 and abs(d[20, 40] - 0.1) < 1e-6 and 90 < (d > 0.5).sum() < 130       # π 6² ≈ 113
    st.sky(replace(PLAIN, clouds=0.9, cloud_color=(1, 1, 1)))
    assert (buf(st, "albedo")[..., 0] > 0.2).mean() > 0.4
    big = Stage(200, 150, "cpu")
    big.begin()
    big.sky(replace(PLAIN, stars=1.0))
    n = (big.g.g.albedo.numpy()[..., 2] > 0.12).sum()
    assert 3 < n < 60


def test_skies_mix():
    a, b = Sky(stars=0.0, light=(0, 0, 0)), Sky(stars=1.0, light=(1, 1, 1))
    assert Sky.mix(a, b, 0) is a and Sky.mix(a, b, 1) is b
    m = Sky.mix(a, b, 0.25)
    assert m.stars == 0.25 and m.light == (0.25,) * 3


# ── land ──
def test_the_front_ridge_hides_those_behind_and_repeats(st):
    land = Land([Ridge(np.full(10, 20.0), 40, (1, 0, 0), 0.0, 0.9, grain=0), Ridge([0.0, 8.0], 40, (0, 1, 0), 1.0, 0.1, solid=1, grain=0)])
    st.begin(color=(0, 0, 0))
    st.land(land)
    a, far, solid = buf(st, "albedo"), buf(st, "far"), buf(st, "solid")
    assert (a[:20] == 0).all()
    assert (a[20:32, :, 0] == 1).all() and (solid[20:32] == 0).all()
    assert (a[34, 1::2, 1] == 1).all() and (a[34, 0::2, 0] == 1).all()                          # every other column is high
    assert (far[40:] == np.float32(0.1)).all() and (solid[40:] == 1).all()
    assert land.height(3) == 32 and land.height(-2) == 40 and (land.height(np.array([0, 1])) == [40, 32]).all()


def test_near_ridges_move_with_the_camera_and_far_ones_less(st):
    line = np.zeros(64)
    line[30] = 20
    land = Land([Ridge(line, 40, (1, 0, 0), 0.5, 0.5, grain=0), Ridge(line * 0.5, 40, (0, 1, 0), 1.0, 0.0, grain=0)])
    st.begin(camera=(10, 0), color=(0, 0, 0))
    st.land(land)
    a = buf(st, "albedo")
    assert np.flatnonzero(a[22, :, 0]).tolist() == [25] and np.flatnonzero(a[35, :, 1]).tolist() == [20]
    st.begin(camera=(-64 * 1000 + 10, 0), color=(0, 0, 0))                                       # far to the left: the same again
    st.land(land)
    assert np.flatnonzero(buf(st, "albedo")[35, :, 1]).tolist() == [20]


def test_land_and_actors_keep_step_at_any_camera(st):
    """The kernel's 32-bit floats round 0.3 * camera differently: things slid by a pixel on the ground for a frame."""
    line = np.zeros(4096)
    line[::7], line[::11] = 5, 3
    land, x = Land([Ridge(line, 20, (1, 1, 1), 0.3, grain=0)]), np.arange(W)
    for c in np.concatenate([(np.arange(40) + 0.5) / 0.3 + d for d in (-1e-6, 0, 1e-6)]):
        st.begin(camera=(c, 0), color=(0, 0, 0))
        st.land(land)
        top = (buf(st, "albedo")[..., 0] > 0).argmax(0)
        assert (top == 20 - line[(x + st._cam(0.3)[0]) % 4096]).all(), c


@pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a second device")
def test_land_and_fires_can_go_from_one_device_to_another():
    land, fires, shots = Land([Ridge([3.0, 4.0], 30, (0.2, 0.3, 0.2))]), Fires(), []
    fires.add(20, 30)
    for dev in ("cpu", "cuda:0", "cpu"):
        s = Stage(W, H, dev)
        s.begin()
        s.sky(PLAIN)
        s.land(land)
        s.fires(fires)
        shots.append(np.asarray(s.image()).astype(int))
    assert np.abs(shots[0] - shots[1]).max() <= 2 and (shots[0] == shots[2]).all()


def test_a_ridge_needs_heights(st):
    with pytest.raises(ValueError):
        st.land(Land([Ridge([], 40, (1, 1, 1))]))
    st.land(Land([]))


# ── fire ──
def test_a_fire_burns_upwards_from_its_base_and_lights_the_scene(st):
    fires = Fires(4)
    fires.add(32, 40, 10, 16, smoke=0)
    for t in (0.0, 1.3, 100.7):
        st.begin(color=(0, 0, 0), t=t)
        st.fires(fires)
        ys, xs = np.nonzero(buf(st, "emit")[..., 0])
        assert len(ys) > 40 and ys.max() == 39 and ys.min() >= 40 - 1.3 * 16 - 0.5 and abs(xs.mean() - 31.5) < 4 and np.ptp(xs) < 22
        assert (buf(st, "emit")[..., 0] >= buf(st, "emit")[..., 2]).all()
    st.image()
    f = st.light.fluence.numpy()
    assert f[34, 45, 0] > 0.05 and f[34, 45, 0] > 2 * f[34, 45, 2]


def test_fires_go_out_and_refuse_too_many(st):
    fires = Fires(1)
    k = fires.add(32, 40)
    with pytest.raises(ValueError):
        fires.add(1, 1)
    st.begin(color=(0, 0, 0))
    st.fires(fires)
    assert buf(st, "emit").any()
    fires.rows[k, 3] = 0
    st.begin(color=(0, 0, 0))
    st.fires(fires)
    assert not buf(st, "emit").any() and not st.light._lamps


def test_smoke_rises_with_the_wind_and_is_not_light(st):
    st.wind.steady = st.wind.state.steady = 0.6
    fires = Fires()
    fires.add(20, 47, 6, 7, smoke=1.0)
    total = np.zeros((H, W))
    for t in np.linspace(0, 9, 12):
        st.begin(color=(0, 0, 0), t=t)
        st.fires(fires)
        total += buf(st, "albedo")[..., 0]
    assert total[:36].sum() > 1
    xs = np.arange(W) + 0.5
    lean = [(total[r] * xs).sum(-1).sum() / max(total[r].sum(), 1e-6) for r in (slice(14, 20), slice(30, 36))]
    assert lean[0] > lean[1] > 20


# ── particles ──
def test_particles_are_lit_or_shine(st):
    solid, glow = Particles(4, far=0.4), Particles(4, glow=True, power=3.0)
    solid.emit(1, 10, 10, speed=(0, 0), color=(0.5, 0.5, 0.5), jitter=0)
    glow.emit(1, 20, 10, speed=(0, 0), color=(1, 0.5, 0), jitter=0)
    st.begin(color=(0, 0, 0))
    st.particles(solid)
    st.particles(glow)
    a, e = buf(st, "albedo"), buf(st, "emit")
    assert np.allclose(a[10, 10], to_linear(0.5), atol=1e-5) and buf(st, "lit")[10, 10] == 1 and abs(buf(st, "far")[10, 10] - 0.4) < 1e-6
    assert np.allclose(e[10, 20], np.array([3, 3 * to_linear(0.5), 0]), atol=1e-4) and (e > 0).any(-1).sum() == 1


# ── the sun ──
def test_the_sun_casts_shadows_away_from_it(st):
    st.look = Look(sun=(1, 1, 1), sun_from=(0.0, -1.0))
    box = Actors(sheet(), 4)
    box.add("box", 30, 20, scale=2)
    st.begin(color=(1, 1, 1))
    buf(st, "lit")[:] = 1
    st.actors(box)
    a = np.asarray(st.image()).astype(int)[..., 0]
    assert a[40, 10] > 250 and a[40, 30] < 60 and a[4, 30] > 250                                 # beside, below, above
    st.look = Look(sun=(1, 1, 1), sun_from=(-0.7071, -0.7071))
    a = np.asarray(st.image()).astype(int)[..., 0]
    assert a[34, 46] < 60 and a[34, 20] > 250


def test_the_sun_shines_on_what_faces_it(st):
    st.look = Look(sun=(0.4,) * 3, sun_from=(1.0, 0.0))
    st.begin(color=(1, 1, 1))
    buf(st, "lit")[:] = 1
    buf(st, "normal")[:, :20] = (0.8, 0)
    buf(st, "normal")[:, 40:] = (-0.8, 0)
    a = np.asarray(st.image()).astype(int)[20, :, 0]
    assert a[10] > a[30] > a[50]


# ── the frame ──
def test_present_solves_the_light_once_a_frame(st):
    calls = []
    solve = st.light.solve
    st.light.solve = lambda *a, **k: (calls.append(k["sky"]), solve(*a, **k))
    st.begin()
    st.sky(replace(PLAIN, light=(0.1, 0.1, 0.1)))
    one = np.asarray(st.image())
    two = np.asarray(st.image())
    assert calls == [(0.1, 0.1, 0.1)] and (one == two).all()
    st.begin()
    st.image()
    assert len(calls) == 2


def test_layers_follow_the_camera_by_their_parallax(st):
    a = Actors(sheet(), 4)
    a.add("box", 50, 30)
    for parallax, at in ((1.0, 30), (0.5, 40), (0.0, 50)):
        st.begin(camera=(20, 0), color=(0, 0, 0))
        st.actors(a, parallax)
        xs = np.flatnonzero(buf(st, "albedo")[26].any(-1))
        assert xs.tolist() == [at - 2, at - 1, at, at + 1]


def test_an_app_can_use_a_stage_as_its_canvas():
    class G(Game):
        def draw(self, stage, alpha):
            stage.begin(t=1.0)
            stage.sky(PLAIN)
    app = App(canvas=Stage(W, H, "cpu"))
    assert app.headless(G(), 2) is app.canvas and app.canvas.image(128, 96).size == (128, 96)
    pix = wp.zeros(W * H, dtype=wp.uint32, device="cpu")
    app.picture(G(), 1.0, pix, W, H)
    assert pix.numpy().any()


def test_fade_and_cut(st):
    st.begin(color=(1, 1, 1))
    st.fade = 0.0
    assert not np.asarray(st.image()).any()
    st.fade = 1.0
    st.light.fluence.fill_(wp.vec3(1, 1, 1))
    st.cut()
    assert not st.light.fluence.numpy().any()


def test_one_batch_can_draw_on_canvases_of_two_sizes():
    from kor.canvas import Canvas
    b = SpriteBatch(sheet())
    for w, h in ((32, 32), (300, 200), (32, 32)):
        cv = Canvas(w, h, "cpu")
        cv.clear((0, 0, 0))
        b.begin()
        b.draw("box", w - 4, h - 4)
        b.flush(cv)
        assert (cv.color.numpy()[..., 0] > 0.5).sum() == 24


@pytest.mark.skipif(not wp.is_cuda_available(), reason="needs CUDA")
def test_frames_are_the_same_as_one_graph():
    from kor.launch import FrameGraph
    pictures = []
    for graphs in (True, False):
        st = Stage(W, H, "cuda:0")
        graph, fires, pix = FrameGraph(st.dev, graphs), Fires(), wp.zeros(W * H, dtype=wp.uint32, device=st.dev)
        fires.add(30, 40, 8, 12)
        land = Land([Ridge(np.full(8, 6.0), 46, (0.3, 0.2, 0.1), solid=1.0)])
        for i in range(12):
            with graph:
                st.wind.update(1 / 60)
                st.begin((i, 0), i / 60)
                st.sky(replace(PLAIN, clouds=0.4, stars=1.0))
                st.land(land)
                st.fires(fires)
                st.present(pix, W, H)
            pictures.append(pix.numpy().copy())
    assert all((a == b).all() for a, b in zip(pictures[:12], pictures[12:]))
