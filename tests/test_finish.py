"""kor.finish: from surfaces and light to the window's pixels. On the CPU device, with a light field filled by hand."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from kor import finish as F
from kor.finish import Finish, Look, Overlay, Water
from kor.font import add_font, text
from kor.gbuffer import GBuffer, to_linear, to_srgb
from kor.sprites import Sheet, SpriteBatch
from kor.wind import Wind

W, H = 48, 40
STILL = Water(20.0, ripple=0.0, glint=0.0, clarity=1.0, reach=1.0)


class Scene:
    """Surfaces and light as numpy arrays; shot() sends them off and gives the window's pixels, top row first."""

    def __init__(self, w=W, h=H):
        self.gb = GBuffer(w, h, "cpu")
        self.light = SimpleNamespace(**{n: wp.zeros((h, w), dtype=wp.vec3, device="cpu") for n in ("fluence", "lx", "ly")})
        for n in ("albedo", "lit", "normal", "gloss", "emit", "far"):
            setattr(self, n, getattr(self.gb.g, n).numpy())   # on the CPU these are views
        self.flu, self.lx, self.ly = (getattr(self.light, n).numpy() for n in ("fluence", "lx", "ly"))
        self.fin = Finish(self.gb, self.light)

    def shot(self, look=Look(), *args, w=None, h=None, **kw):
        g = self.gb
        return np.asarray(self.fin.image(w or g.W, h or g.H, look, *args, **kw)).astype(int)


@pytest.fixture
def s():
    return Scene()


# ── surfaces and light ──
def test_flat_colours_come_out_as_drawn(s):
    v = np.arange(W * H * 3).reshape(H, W, 3) * 7 % 256
    s.albedo[:] = to_linear(v / 255)
    assert (s.shot() == v).all()                                              # every level 0 … 255
    assert (s.shot(w=W * 4, h=H * 4) == v.repeat(4, 0).repeat(4, 1)).all()
    assert abs(s.shot(w=W * 3, h=H * 3) - v.repeat(3, 0).repeat(3, 1)).max() <= 1


def test_seams_are_blended_exactly_at_uneven_scales(s):
    s.albedo[:, 1::2] = 0.5
    a = s.shot(w=W * 5 // 2, h=H)[0, :5, 0]                                    # 2½ window pixels each
    assert abs(a - np.round(255 * to_srgb([0, 0, 0.25, 0.5, 0.5]))).max() <= 1
    small = s.shot(w=W // 2, h=H // 2)                                        # smaller than the canvas: averages
    assert abs(small - 255 * to_srgb(0.25)).max() <= 1


def test_light_is_smooth_while_pixels_stay_crisp(s):
    s.albedo[:], s.lit[:] = 0.5, 1
    s.flu[:, W // 2:] = 1
    a = s.shot(w=W * 8, h=H)[5, :, 0]
    edge = a[W * 4 - 4:W * 4 + 4]
    assert a[W * 4 - 5] == 0 and (np.diff(edge) > 0).all()                    # a ramp from texel centre to texel centre
    s.flu[:] = 1
    s.albedo[:, W // 2:] = 0.1
    a = s.shot(w=W * 8, h=H)[5, :, 0]
    assert np.ptp(a[:W * 4]) <= 1 and np.ptp(a[W * 4:]) <= 1 and a[W * 4 - 1] > a[W * 4] + 50


def test_relief_and_gloss_follow_the_light(s):
    s.albedo[:], s.lit[:], s.flu[:], s.lx[:] = 0.3, 1, 0.5, 0.4               # light from the right
    s.normal[:, 10], s.normal[:, 20] = (0.7, 0), (-0.7, 0)
    a = s.shot()[5, :, 0]
    assert a[10] > a[0] + 10 and a[20] < a[0] - 10
    s.gloss[:] = 1
    b = s.shot()[5, :, 0]
    assert b[10] > a[10] + 10 and abs(b[20] - a[20]) <= 1                     # a highlight only where it faces the light
    s.lit[:] = 0
    assert np.ptp(s.shot()[5]) <= 1                                           # shown as drawn: neither


def test_emission_is_added_and_ambient_lights(s):
    s.albedo[:], s.lit[:] = 0.2, 1
    s.emit[3, 3] = 0.3
    a = s.shot(Look(ambient=(1, 1, 1)))
    assert abs(a[3, 3] - 255 * to_srgb(0.5)).max() <= 1 and abs(a[9, 9] - 255 * to_srgb(0.2)).max() <= 1
    assert (s.shot()[9, 9] == 0).all()


def test_ambient_counts_in_relief_and_a_dark_pixel_never_flashes(s):
    s.albedo[:], s.lit[:], s.normal[:], s.lx[:] = 0.2, 1, (0.5, 0), 0.4
    s.flu[:] = 0.5
    assert abs(s.shot(Look(ambient=(0.5,) * 3))[5, 5] - 255 * to_srgb(0.2 * 1.2)).max() <= 1       # (0.5 + 0.5) + 0.4 · 0.5
    s.flu[10, 10] = 0                                                         # its lx says more than its fluence
    a = s.shot(w=W * 4, h=H * 4)[40:44, 40:44]
    assert a.max() <= 255 * to_srgb(0.2 * 2 * 0.31) + 1


def test_much_gloss_is_a_small_highlight(s):
    s.lit[:], s.flu[:], s.lx[:], s.albedo[:] = 1, 0.5, 0.4, 0.02
    s.normal[:, :, 0] = np.linspace(-0.9, 0.9, W)
    wide = []
    for g in (0.2, 1.0):
        s.gloss[:] = 0
        plain = to_linear(s.shot()[5, :, 0] / 255)
        s.gloss[:] = g
        extra = to_linear(s.shot()[5, :, 0] / 255) - plain
        wide.append((extra > 0.5 * extra.max()).sum())
    assert wide[1] < 0.7 * wide[0]


def test_exposure_scales_light_and_its_bloom(s):
    s.albedo[:] = 0.1
    assert abs(s.shot(Look(exposure=2.0)) - 255 * to_srgb(0.2)).max() <= 1
    s.albedo[:], s.emit[18:23, 18:23] = 0.01, 0.8                              # 0.8 in all: bright only when exposed longer
    plain = Look(threshold=1.8)
    assert (s.shot(replace(plain, bloom=1.0)) == s.shot(plain)).all()
    long = replace(plain, exposure=4.0)
    assert s.shot(replace(long, bloom=1.0))[20, 24, 0] > s.shot(long)[20, 24, 0] + 3


def test_colours_may_be_lists_or_arrays(s):
    s.albedo[:], s.lit[:] = 0.5, 1
    for c in ([1, 0.5, 0], np.array([1, 0.5, 0])):
        assert (s.shot(Look(ambient=c)) == s.shot(Look(ambient=(1, 0.5, 0)))).all()
        assert Look.mix(Look(ambient=c), Look(), 0.5).ambient == (0.5, 0.25, 0)


# ── mist ──
def test_mist_covers_what_is_far_and_glows_in_the_light(s):
    s.albedo[:], s.far[:, W // 2:] = 0.5, 1
    s.flu[:, -8:] = (1, 0.4, 0.1)
    a = s.shot(Look(mist=3.0, mist_color=(1, 1, 1)))[H - 1]
    assert abs(a[5] - 255 * to_srgb(0.5)).max() <= 1                          # near: clear
    assert (a[W // 2 + 4] < 90).all()                                         # unlit mist is dark …
    assert a[-3, 0] > 230 and a[-3, 0] > a[-3, 1] + 40 > a[-3, 2] + 80         # … by a fire it has the fire's colour


def test_low_mist_stays_low_and_drifts_with_the_wind():
    s = Scene(200, 100)
    s.flu[:], s.far[:] = 1, 0.5
    look, wind = Look(mist_low=1.0, mist_rise=20.0, mist_color=(1, 1, 1)), Wind(0.5, 0.0)
    a = s.shot(look, wind=wind)[..., 0]
    assert a[:20].max() == 0 and a[-10:].max() > 100 and np.ptp(a[-10:]) > 60  # banks, not a layer
    wind.state.travel = 100.0
    b = s.shot(look, wind=wind)[..., 0]
    assert abs(b[-10:, 22:] - a[-10:, :-22]).max() <= 2 < abs(b - a).max()    # moved right by 22 % of the gusts' way
    c = s.shot(look, wind=wind, camera=(30, 0))[..., 0]
    assert abs(c[:, :-30] - b[:, 30:]).max() <= 2                             # and stays in the world when the view moves


def test_mist_thins_upwards_from_the_waterline_even_below_the_view():
    look = Look(mist=1.0, mist_low=1.0, mist_rise=20.0, mist_color=(1, 1, 1))
    tall, top = Scene(60, 120), Scene(60, 70)
    for s in (tall, top):
        s.flu[:], s.far[:] = 1, 1
    a = tall.shot(look, Water(110.0))
    assert abs(a[:70] - top.shot(look, Water(110.0))).max() <= 1              # the bottom of the view changes nothing
    assert a[109].mean() > a[70].mean() + 15 and a[70].mean() > a[0].mean() + 15
    b = tall.shot(look, Water(100.0), camera=(0, 10))                         # the view moves down: all moves up
    assert abs(b[:100] - a[10:110]).max() <= 1


def test_low_mist_is_thin_before_near_things():
    s = Scene(120, 40)
    s.flu[:], s.far[:, 60:] = 1, 1
    a = to_linear(s.shot(Look(mist_low=0.8, mist_color=(1, 1, 1)))[-6:, :, 0] / 255)
    assert 0 < a[:, :60].mean() < 0.3 * a[:, 60:].mean()


# ── water ──
def test_still_water_mirrors_whole_and_leaves_the_shore_alone(s):
    s.albedo[:20] = 0.2
    s.albedo[12:16, 10:14] = (0.9, 0.1, 0.1)
    dry, a = s.shot(), s.shot(Look(), STILL)
    assert (a[:20] == dry[:20]).all()
    red = a[..., 0] > a[..., 1] + 60
    assert set(zip(*np.nonzero(red[20:]))) == {(39 - y - 20, x) for y in range(12, 16) for x in range(10, 14)}


def test_what_stands_before_the_water_covers_it(s):
    s.albedo[:20] = 0.5
    s.albedo[25:, 7], s.far[25:, 7] = (0.0, 1.0, 0.0), -1
    s.albedo[25:, 9] = (0.0, 1.0, 0.0)                                         # (this lies below the surface)
    a = s.shot(Look(), STILL)
    assert (a[30, 7] == (0, 255, 0)).all() and np.ptp(a[30, 9]) < 60


def test_ripples_move_whole_art_pixels_with_wind_and_time():
    s = Scene(120, 80)
    s.albedo[:40] = 0.05
    s.albedo[:40, ::8] = 0.8
    q = Water(40.0, reach=1.0)
    look, wind = Look(ambient=(1, 1, 1)), Wind(0.2, 0.4)
    a = s.shot(look, q, wind=wind, w=480, h=320)
    assert abs(a - a[::4, ::4].repeat(4, 0).repeat(4, 1)).max() <= 1
    assert abs(s.shot(look, q, wind=wind, t=0.5, w=480, h=320) - a)[160:].max() > 40
    wind.state.travel = 60.0
    assert abs(s.shot(look, q, wind=wind, w=480, h=320) - a)[160:].max() > 40


def test_ripples_grow_towards_the_viewer():
    s = Scene(160, 200)
    s.albedo[:120] = np.linspace(0.05, 0.9, 160)[None, :, None]                # so that brightness tells the column
    q = Water(120.0, color=(0, 0, 0), glint=0.0, reach=1.0)
    still = s.shot(Look(), replace(q, ripple=0.0), wind=Wind())
    moved = np.mean([abs(s.shot(Look(), q, wind=Wind(), t=t) - still)[120:, 20:-20, 0].mean(1) for t in range(12)], 0)
    assert moved[4:12].mean() > 0.1 and moved[60:80].mean() > 4 * moved[4:12].mean()


def test_a_gust_roughens_the_water_and_ripples_stay_in_the_world():
    s = Scene(160, 120)
    s.albedo[:60] = np.linspace(0.05, 0.9, 160)[None, :, None]
    q = Water(60.0, color=(0, 0, 0), glint=0.0, reach=1.0)
    still = s.shot(Look(), replace(q, ripple=0.0))
    calm, storm = (np.mean([abs(s.shot(Look(), q, wind=Wind(p, 0.0), t=t) - still)[60:, 20:-20].mean() for t in range(6)])
                   for p in (0.0, 1.0))
    assert storm > 1.8 * calm
    s.albedo[:60] = np.random.default_rng(1).random((60, 1, 1))               # the same everywhere along x: what is left
    a, b = (s.shot(Look(), replace(q, ripple=1.5), camera=(x, 0)) for x in (0, 20))        # to see is the ripples
    assert (a != b).any() and abs(a[61:64, 25:] - b[61:64, 5:-20]).mean() < 0.3 * abs(a[61:64] - b[61:64]).mean()


def test_light_stays_smooth_on_rough_water():
    s = Scene(160, 120)
    s.albedo[:60], s.lit[:60] = 0.5, 1
    s.flu[:] = np.linspace(0, 1, 160)[None, :, None]
    a = s.shot(Look(), Water(60.0, color=(0, 0, 0), glint=0.0, ripple=2.0, reach=0.5), wind=Wind())[70:90, :, 0]
    assert (np.diff(a, axis=1) >= -1).all()                                   # the ripples shift the picture, not the light
    s.flu[:] = np.linspace(0, 1, 120)[:, None, None]
    a = s.shot(Look(), Water(60.0, color=(0, 0, 0), glint=0.0, ripple=2.0, reach=0.5), wind=Wind())[70:90, :, 0]
    assert np.ptp(a, axis=1).max() <= 1 < np.ptp(a)


def test_water_has_its_colour_and_mirrors_less_towards_the_viewer():
    s = Scene(20, 240)
    s.albedo[:150] = 0.5
    a = to_linear(s.shot(Look(), replace(STILL, y=150.0, color=(0, 0, 0)))[:, 5] / 255)
    assert (0.35 < a[152]).all() and a[232, 0] < 0.6 * a[152, 0]              # (far from where the picture ends)
    s.albedo[:], s.flu[:] = 0, 1
    r, g, b = s.shot(Look(), replace(STILL, y=100.0, color=(0.4, 0.1, 0.0)))[190, 5]
    assert r > g + 40 > b + 60
    s.albedo[:100] = 0.5                                                      # what it mirrors takes on its hue, too
    s.flu[:] = 0
    r, g, b = s.shot(Look(), replace(STILL, y=100.0, color=(0.4, 0.1, 0.0)))[170, 5]
    assert r > g + 10 and r > b + 10


def test_glints_and_the_shore_catch_the_light_that_is_there():
    s = Scene(300, 120)
    q = Water(60.0, color=(0, 0, 0))
    assert s.shot(Look(), q, wind=Wind()).max() == 0                          # no light, no glint
    s.flu[:] = 0.6
    a = s.shot(Look(), q, wind=Wind())[..., 0]
    assert a[:60].max() == 0 and (a[60] > 40).all() and np.ptp(a[60]) > 30    # a line at the shore, unevenly bright
    crest = a[66:]
    assert 0.005 < (crest > 90).mean() < 0.15 and 0.05 < ((crest > 20) & (crest <= 90)).mean() < 0.4
    assert s.shot(Look(), replace(q, glint=0.0), wind=Wind()).max() == 0


def test_low_mist_lies_on_the_water_near_the_shore():
    s = Scene(300, 160)
    s.flu[:] = 1
    a = s.shot(Look(mist_low=1.0, mist_rise=40.0, mist_color=(1, 1, 1)), replace(STILL, y=60.0, clarity=0.0, color=(0, 0, 0)))
    assert a[60:70].mean() > 60 and a[-10:].max() < 10


def test_time_never_runs_out():
    s = Scene(160, 100)
    s.albedo[:60], s.flu[:] = np.random.default_rng(1).random((60, 160, 1)), 0.5
    s.emit[40:50, 80:84] = 2.0
    def change(t, dt=1 / 60):
        a, b = (s.shot(F.NIGHT, Water(60.0), wind=Wind(), t=u) for u in (t, t + dt))
        return (abs(a - b).max(-1) > 4).sum()
    usual = np.mean([change(t) for t in range(5)])
    for t in (1.0e6, 1.8e9, F.DAY_LONG - 1 / 120, 3 * F.DAY_LONG - 1 / 120):  # days, time.time(), across the seam
        got = np.mean([change(t + (i / 60 if t < 1e5 else i)) for i in range(5)] if t in (1.0e6, 1.8e9) else [change(t)])
        assert 0.3 * usual < got < 2 * usual


def test_the_mirror_fades_out_above_the_picture():
    s = Scene(20, 100)
    s.albedo[:20] = 0.8
    a = s.shot(Look(), replace(STILL, color=(0.0, 0.0, 0.1)))[:, 5, 0]
    assert a[21] > 100 and a[45:].max() == 0 and (np.diff(a[21:45]) <= 0).all()


def test_a_lamp_draws_a_path_on_moving_water_only():
    s = Scene(200, 120)
    q = Water(40.0, color=(0, 0, 0))
    s.emit[24:34, 97:103] = (3.0, 1.2, 0.3)
    s.emit[5, 30] = 0.7                                                       # a star
    def path(q):
        return np.mean([s.shot(Look(), q, t=t)[70:, :, 0] for t in range(5)], 0)
    a = path(q)
    assert a[:, 85:115].mean() > 3 and a[:, 85:115].mean() > 10 * a[:, 50:70].mean()
    assert a[:, 20:40].mean() < 0.2 * a[:, 85:115].mean()
    assert path(replace(q, ripple=0.0)).max() == 0 and path(replace(q, glint=0.0)).max() == 0


@pytest.mark.parametrize("y", [-5.0, 0.0, 0.5, 39.0, 40.0, 400.0])
def test_any_waterline_is_safe(s, y):
    s.albedo[:] = 0.5
    a = s.shot(F.NIGHT, Water(y), wind=Wind())
    assert a.shape == (H, W, 3)
    if y == H:
        assert (a == s.shot(F.NIGHT, None, wind=Wind())).all()


# ── bloom ──
def test_bloom_spreads_bright_light_only():
    s = Scene(96, 96)
    s.emit[48, 48], s.albedo[10, 10] = 20.0, 0.6
    look = Look(bloom=1.0, threshold=1.0)
    a = s.shot(look)[..., 0]
    assert a[48, 40] > 8 and a[48, 40] > a[48, 28] > 0
    assert abs(int(a[48, 38]) - int(a[48, 58])) <= 6 and abs(int(a[38, 48]) - int(a[58, 48])) <= 6
    assert a[10, 11] <= a[4, 4] + 2                                           # 0.6 is under the threshold: no halo
    s.emit[:] = 0
    s.albedo[:] = 0.3
    assert (s.shot(look) == s.shot()).all()


def test_bloom_of_one_fierce_pixel_is_bounded():
    s = Scene(96, 96)
    look = Look(bloom=1.0)
    s.emit[48, 48] = 100.0
    a = s.shot(look)
    s.emit[48, 48] = 1.0e6
    assert (s.shot(look) == a).all() and a[10, 10].max() < 40


# ── grading ──
def test_shoulder_keeps_the_middle_and_the_order(s):
    v = np.linspace(0, 4, W)
    s.albedo[:] = v[None, :, None]
    plain, soft = s.shot()[0, :, 0], s.shot(Look(shoulder=0.6))[0, :, 0]
    mid = v < 0.6
    assert (plain[mid] == soft[mid]).all()
    assert (np.diff(soft) >= -1).all() and soft[v < 2.5].max() < 255 and plain[v > 1].min() == 255


def test_saturation_contrast_tints_and_vignette(s):
    s.albedo[:, :24], s.albedo[:, 24:] = (0.02, 0.05, 0.03), (0.5, 0.7, 0.4)
    plain = s.shot()
    grey = s.shot(Look(saturation=0.0))
    assert np.ptp(grey, axis=-1).max() <= 1
    hard = s.shot(Look(contrast=1.3))
    assert hard[9, 0, 1] < plain[9, 0, 1] and hard[9, 40, 1] > plain[9, 40, 1]
    split = s.shot(Look(shadows=(1, 1, 1.4), highlights=(1.4, 1, 1))) - plain
    assert split[9, 0, 2] > split[9, 0, 0] and split[9, 40, 0] > split[9, 40, 2]
    dark = s.shot(Look(vignette=0.5))
    assert (dark[0, 0] < plain[0, 0]).all() and abs(dark[20, 24] - plain[20, 24]).max() <= 1


def test_dark_ramps_are_dithered():
    s = Scene(8, 8)
    s.albedo[:] = to_linear(10.3 / 255)
    a = s.shot(w=256, h=256)[..., 0]
    assert set(np.unique(a)) == {10, 11} and abs(a.mean() - 10.3) < 0.03


def test_mix_goes_smoothly_from_look_to_look(s):
    assert Look.mix(F.DAY, F.NIGHT, 0) is F.DAY and Look.mix(F.DAY, F.NIGHT, 1) is F.NIGHT
    m = Look.mix(F.DAY, F.NIGHT, 0.25)
    assert m.exposure == pytest.approx(0.75 * F.DAY.exposure + 0.25 * F.NIGHT.exposure)
    assert m.ambient == pytest.approx(0.75 * np.array(F.DAY.ambient) + 0.25 * np.array(F.NIGHT.ambient))
    s.albedo[:], s.lit[:] = 0.4, 1
    seen = [s.shot(Look.mix(F.DAY, F.NIGHT, k)).mean() for k in np.linspace(0, 1, 6)]
    assert (np.diff(seen) < 0).all()                                          # (also: a new Look reaches the kernels)


def test_fade_darkens_everything(s):
    s.albedo[:] = 1.0
    s.fin.fade = 0.5
    assert abs(s.shot() - 127.5).max() <= 1
    s.fin.fade = 0.0
    assert s.shot().max() == 0


# ── the overlay ──
@pytest.fixture(scope="module")
def sheet():
    sh = Sheet()
    add_font(sh)
    return sh.build("cpu")


def test_overlay_is_drawn_unlit_over_the_graded_picture(s, sheet):
    s.albedo[:] = 0.5
    hud, b = Overlay(W, H, "cpu"), SpriteBatch(sheet)
    b.rect(4, 4, 10, 10, (1.0, 0.2, 0.0))
    b.rect(20, 4, 10, 10, (0.0, 0.0, 1.0), alpha=0.5)
    b.rect(34, 4, 6, 6, (0.2, 0.0, 0.0), lit=0.0)
    hud.show(b)
    look = replace(F.NIGHT, bloom=0.0)
    under, a = s.shot(look, w=W * 2, h=H * 2)[::2, ::2], s.shot(look, None, hud, w=W * 2, h=H * 2)[::2, ::2]
    assert (a[8, 8] == (255, 51, 0)).all()
    assert abs(a[8, 24] - (under[8, 24] * 0.5 + (0, 0, 127.5))).max() <= 2
    assert abs(a[8, 36] - np.minimum(under[8, 36] + (51, 0, 0), 255)).max() <= 2              # lit=0: adds light
    assert abs(a[20:] - under[20:]).max() <= 2


def test_overlay_is_redrawn_only_when_it_changed(s, sheet):
    hud, b = Overlay(W, H, "cpu"), SpriteBatch(sheet)
    def show(word):
        b.begin()
        text(b, word, 2, 2, shadow=None)
        hud.show(b)
        return hud.rgba.numpy().copy()
    one = show("Day 1")
    assert (one == 0xFFFFFFFF).sum() > 20 and hud.draws == 1
    assert (show("Day 1") == one).all() and hud.draws == 1
    two = show("Day 2")
    assert (two != one).any() and hud.draws == 2
    hud.show()                                                                # nothing at all: empty again
    assert hud.rgba.numpy().max() == 0 and hud.draws == 3
    assert hud.stale(1, "x") and not hud.stale(1, "x") and hud.stale(2, "x")


def test_hud_and_fade_find_no_more_than_white_below(s, sheet):
    s.albedo[:] = 1.0
    look = Look(highlights=(1.4, 1.0, 1.0), saturation=1.3)
    hud, b = Overlay(W, H, "cpu"), SpriteBatch(sheet)
    b.rect(0, 0, W, H, (0, 0, 0), alpha=0.5)
    hud.show(b)
    assert abs(s.shot(look, None, hud) - 127.5).max() <= 1
    s.fin.fade = 0.5
    assert abs(s.shot(look) - 127.5).max() <= 1


def test_overlay_follows_a_rebuilt_sheet_and_must_fit(s):
    sh = Sheet()
    sh.add("dot", np.full((2, 2, 4), 255, np.uint8), (0, 0))
    hud, b = Overlay(W, H, "cpu"), SpriteBatch(sh.build("cpu"))
    b.draw("dot", 3, 3)
    hud.show(b)
    old = sh.regions["dot"]
    sh.replace("dot", np.full((2, 2, 4), (255, 0, 0, 255), np.uint8), (0, 0))
    sh.build("cpu")
    assert sh.regions["dot"] == old                                           # the rows are the same, the picture is not
    hud.show(b)
    assert hud.draws == 2 and hud.rgba.numpy()[3, 3] == 0xFF0000FF
    with pytest.raises(ValueError):
        s.shot(Look(), None, Overlay(W, H - 1, "cpu"))


# ── the frame ──
def test_same_input_same_pixels_and_fixed_launches(s):
    s.albedo[:], s.lit[:], s.flu[:], s.emit[10, 10] = 0.4, 1, 0.5, 5
    wind = Wind()
    def frame(t, water):
        return s.shot(F.STORM, water, None, wind, t, (3.5, 0))
    a = frame(1.0, Water(20.0))
    n = [len(o._cmds) for o in (s.fin, *s.fin.levels)]
    assert (frame(2.0, Water(20.0)) != a).any()
    frame(1.0, None)                                                          # without water: the same launches
    assert (frame(1.0, Water(20.0)) == a).all()
    assert [len(o._cmds) for o in (s.fin, *s.fin.levels)] == n


@pytest.mark.parametrize("look", [F.DAY, F.DUSK, F.NIGHT, F.STORM])
def test_presets_leave_room_at_both_ends(s, look):
    s.albedo[:], s.lit[:] = np.linspace(0, 1, W)[None, :, None], 1
    s.flu[:] = 0.6 if look is not F.NIGHT else 0.1
    a = s.shot(look, Water(30.0), wind=Wind())[5]
    assert a.max() < 255 and a.max() > 40 and (np.diff(a.sum(-1)) >= -3).all()


def test_a_window_without_area_is_no_error(s):
    s.fin.render(wp.zeros(1, dtype=wp.uint32, device="cpu"), 0, 0, F.DAY)


@pytest.mark.parametrize("size", [(1, 1), (1, 9), (9, 1), (3, 5)])
def test_tiny_canvases_and_odd_windows(size):
    s = Scene(*size)
    s.albedo[:] = 0.5
    for w, h in ((1, 1), (137, 3), (13, 17)):
        assert abs(s.shot(Look(bloom=1.0), w=w, h=h) - 255 * to_srgb(0.5)).max() <= 1
        s.shot(F.NIGHT, Water(size[1] / 2), wind=Wind(), w=w, h=h)
