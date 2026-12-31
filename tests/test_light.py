"""kor.light against a brute-force reference, and against what light must never do. On Warp's CPU device."""

import numpy as np
import pytest
import warp as wp

from kor.gbuffer import GBuffer
from kor.light import LightField, sample_bilinear

W, H = 96, 72


@wp.kernel
def k_reference(solid: wp.array2d(dtype=float), emit: wp.array2d(dtype=wp.vec3), sky: wp.vec3, rays: int, stride: int,
                out: wp.array3d(dtype=wp.vec3)):
    """Many rays from the middle of a pixel, from edge to edge. Knows nothing of kor.light; what glows must be solid."""
    i, j = wp.tid()
    h, w = solid.shape[0], solid.shape[1]
    F, X, Y = wp.vec3(), wp.vec3(), wp.vec3()
    for r in range(rays):
        th = 6.2831853 * (float(r) + 0.5) / float(rays)
        dx, dy = wp.cos(th), wp.sin(th)
        x, y = int(j * stride), int(i * stride)
        ix, iy = 1.0 / wp.max(wp.abs(dx), 1.0e-6), 1.0 / wp.max(wp.abs(dy), 1.0e-6)
        tx, ty, at = float(0.5 * ix), float(0.5 * iy), float(0.0)
        L, t, first = wp.vec3(), float(1.0), int(1)
        while x >= 0 and y >= 0 and x < w and y < h and t > 1.0e-4:
            to = wp.min(tx, ty)
            if first == 0:                                  # its own pixel doesn't count
                a = 1.0 - wp.pow(wp.max(1.0 - solid[y, x], 1.0e-9), to - at)
                L += emit[y, x] * (t * a)
                t *= 1.0 - a
            first, at = 0, to
            if tx < ty:
                x += wp.where(dx > 0.0, 1, -1)
                tx += ix
            else:
                y += wp.where(dy > 0.0, 1, -1)
                ty += iy
        if dy < 0.0 and (x < 0 or y < 0 or x >= w or y >= h):
            L += sky * t
        F += L
        X += L * dx
        Y += L * dy
    out[0, i, j] = F / float(rays)
    out[1, i, j] = X / float(rays)
    out[2, i, j] = Y / float(rays)


class Scene:
    def __init__(self, w=W, h=H):
        self.w, self.h = w, h
        self.gb = GBuffer(w, h, "cpu")
        self.gb.wipe(albedo=(0.5, 0.5, 0.5), lit=1.0)
        g = self.gb.g
        self.solid, self.emit, self.albedo = g.solid.numpy(), g.emit.numpy(), g.albedo.numpy()    # (views on the CPU)

    def light(self, frames=1, sky=(0, 0, 0), lamps=(), **settings):
        lf = LightField(self.w, self.h, "cpu")
        for k, v in (dict(reach=0, bounce=0.0, soak=0) | settings).items():
            setattr(lf, k, v)
        for _ in range(frames):
            for a in lamps:
                lf.lamp(*a)
            lf.solve(self.gb, sky)
        return lf

    def reference(self, sky=(0, 0, 0), rays=300, stride=3):
        out = wp.zeros((3, -(-self.h // stride), -(-self.w // stride)), dtype=wp.vec3, device="cpu")
        wp.launch(k_reference, out.shape[1:], [self.gb.g.solid, self.gb.g.emit, wp.vec3(*sky), rays, stride, out], device="cpu")
        return out.numpy()


def test_matches_brute_force():
    s = Scene()
    s.emit[56:64, 44:52], s.solid[56:64, 44:52] = (6, 3, 1), 1     # a hot block …
    s.solid[30:33, 30:60] = 1                                       # … under a roof,
    s.solid[20:, 72:76] = 0.3                                       # with a tree beside it,
    s.solid[40:, 14] = 1                                            # and a thin wall
    s.solid[66:] = 1
    lf, sky = s.light(sky=(0.1, 0.2, 0.4)), (0.1, 0.2, 0.4)
    F, X, Y = s.reference(sky)
    there = (s.solid == 0)[::3, ::3]
    mean = F[there].mean()
    for name, ref, most in (("fluence", F, 0.05), ("lx", X, 0.04), ("ly", Y, 0.04)):
        got = getattr(lf, name).numpy()[::3, ::3]
        assert np.abs(got - ref)[there].mean() < most * mean, name
    assert abs(lf.fluence.numpy()[::3, ::3][there].mean() / mean - 1) < 0.03


def test_light_all_around_is_one():
    s = Scene()
    for edge in (np.s_[:3], np.s_[-3:], np.s_[:, :3], np.s_[:, -3:]):
        s.emit[edge], s.solid[edge] = 1, 1
    lf = s.light()
    F = lf.fluence.numpy()[6:-6, 6:-6]
    assert F.min() > 0.995 and F.max() < 1.005
    assert np.abs(lf.lx.numpy()[6:-6, 6:-6]).max() < 0.01


def test_open_sky_is_half_and_comes_from_above():
    lf = Scene().light(sky=(1, 1, 1))
    assert np.allclose(lf.fluence.numpy(), 0.5, atol=0.005)
    assert np.allclose(lf.ly.numpy(), -1 / np.pi, atol=0.015)       # the mean of sin over the upper half
    assert np.abs(lf.lx.numpy()).max() < 0.01


def test_ground_ends_the_sky_and_not_at_the_edge_of_the_picture():
    s = Scene()
    s.solid[40:] = 1
    F = s.light(sky=(1, 1, 1)).fluence.numpy()[..., 0]
    assert F[39].min() > 0.45 and F[39].max() < 0.51
    assert F[42:].max() < 0.01                                      # (nothing shines in from the sides or from below)


@pytest.mark.parametrize("off", (0, 1))
@pytest.mark.parametrize("shape", ("box", "ring"))
def test_a_wall_one_pixel_thick_is_tight(shape, off):
    s = Scene()
    Y, X = np.mgrid[:H, :W]
    dx, dy = X - 48 - off, Y - 36
    if shape == "box":
        d = np.maximum(abs(dx), abs(dy))
        s.solid[d == 20] = 1
    else:                                                           # its pixels touch only at the corners here and there
        d = np.hypot(dx, dy)
        s.solid[abs(d - 20) < 0.5] = 1
    F = s.light(lamps=[(48, 36, 4, (20, 20, 20))]).fluence.numpy()[..., 0]
    assert F[d < 18].min() > 1
    assert F[d > 21].max() < 1e-3


def test_half_solid_dims():
    s = Scene()
    lamp = [(20, 36, 4, (5, 5, 5))]
    clear = s.light(lamps=lamp).fluence.numpy()[36, 60, 0]
    s.solid[:, 40:43] = 0.3
    assert s.light(lamps=lamp).fluence.numpy()[36, 60, 0] / clear == pytest.approx(0.7 ** 3, rel=0.1)


def test_lamp_is_as_bright_as_a_disc_and_round():
    s = Scene(160, 160)
    F = s.light(lamps=[(80, 80, 5, (3, 2, 1))]).fluence.numpy()
    Y, X = np.mgrid[:160, :160] + 0.5
    r = np.hypot(X - 80, Y - 80)
    for d in (20, 40, 70):
        ring = F[abs(r - d) < 1]
        assert np.allclose(ring.mean(0), np.array((3, 2, 1)) * 2 * np.arcsin(5 / d) / (2 * np.pi), rtol=0.05)
        assert ring[:, 0].std() < 0.05 * ring[:, 0].mean()          # no star, no brighter diagonals
    lf = s.light(lamps=[(80, 80, 5, (3, 2, 1))])
    assert lf.lx.numpy()[80, 120, 0] < -0.9 * lf.fluence.numpy()[80, 120, 0]     # it comes from the left there


def test_reach_shortens_light_but_not_the_sky():
    s = Scene()
    lamp = [(10, 36, 4, (5, 5, 5))]
    a, b = s.light(lamps=lamp).fluence.numpy(), s.light(lamps=lamp, reach=40).fluence.numpy()
    assert b[36, 70, 0] / a[36, 70, 0] == pytest.approx(np.exp(-60 / 40), rel=0.08)
    assert np.allclose(s.light(sky=(1, 1, 1), reach=20).fluence.numpy(), 0.5, atol=0.005)


def test_lamps_add_up_in_any_order_and_any_number():
    s, rng = Scene(), np.random.default_rng(0)
    rows = np.column_stack((rng.uniform(0, W, 300), rng.uniform(0, H, 300), rng.uniform(1, 9, 300), rng.random((300, 3))))
    a = s.light(lamps=[(*r[:3], r[3:]) for r in rows]).fluence.numpy()
    lf = LightField(W, H, "cpu")
    lf.reach, lf.bounce, lf.soak = 0, 0.0, 0
    lf.lamps(rows[::-1])
    lf.solve(s.gb)
    assert np.array_equal(a, lf.fluence.numpy())
    lf.solve(s.gb)                                                  # lamps are for one frame
    assert lf.fluence.numpy().max() == 0


def test_lamps_off_screen_fade_out():
    s = Scene()
    F = [s.light(lamps=[(-d, 36, 4, (5, 5, 5))]).fluence.numpy()[36, 4, 0] for d in (0, 4, 10, 16, 20, 40, 60, 80)]
    assert all(b <= a for a, b in zip(F, F[1:]))
    assert F[3] > 0.1 * F[0] > 0 and F[-1] == 0
    assert F[4] > 0.75 * F[3]                                       # no jump where the margin ends


def test_bounce_takes_the_colour_and_keeps_the_energy():
    s = Scene()
    s.solid[:, 60:] = 1
    s.albedo[:, 60:] = (0.9, 0.1, 0.1)
    lamp = [(40, 36, 4, (5, 5, 5))]
    one, many = s.light(lamps=lamp, bounce=1.0).fluence.numpy(), s.light(6, lamps=lamp, bounce=1.0).fluence.numpy()
    r, g = (many - one)[36, 55, :2]
    assert np.allclose(one[36, 55], one[36, 55, 0]) and r > 5 * g > 0
    # in a closed white room light builds up to its limit, 1 / (1 − albedo), and stays there
    s = Scene()
    s.solid[:], s.albedo[:] = 1, 0.9
    s.solid[10:-10, 10:-10] = 0
    s.emit[:] = np.where(s.solid[..., None] == 1, 1, 0)
    lf = s.light(120, bounce=1.0, soak=12)
    F = lf.fluence.numpy()
    assert 9 < F[15, 48, 0] < 10.5 and F.max() < 10.5
    s.solid[30:34, 40:50] = 0.5                                     # (smoke in it swallows some, and adds nothing)
    assert s.light(120, bounce=1.0, soak=12).fluence.numpy().max() < F.max()


def test_walls_throw_back_what_falls_on_them():
    s = Scene()
    s.solid[:], s.albedo[:] = 1, (0.8, 0.5, 0.2)
    s.solid[10:-9, 11:-10] = 0
    s.emit[s.solid == 1] = 1
    lf = s.light(bounce=1.0)                                        # light of 1 falls on every wall …
    s.emit[:] = 0
    lf.solve(s.gb)                                                  # … and a matt wall returns its albedo of that
    assert np.allclose(lf.fluence.numpy()[14:-13, 15:-14], (0.8, 0.5, 0.2), rtol=0.05)
    s = Scene()                                                     # a white floor under an open sky: half the light from each
    s.solid[60:], s.albedo[:] = 1, 0.9
    F = [s.light(n, sky=(1, 1, 1), bounce=1.0).fluence.numpy()[56, 48, 0] for n in (1, 2, 6)]
    assert F[0] == pytest.approx(0.5, abs=0.01)
    assert F[1] == pytest.approx(0.5 + 0.9 * 0.48, abs=0.02) and F[2] == pytest.approx(F[1], rel=0.01)


@pytest.mark.parametrize("wall", (1, 2, 5))
def test_bounce_and_soak_get_through_no_wall(wall):
    s = Scene()
    s.albedo[:] = 0.9
    d = np.maximum(abs(np.arange(W) - 48), abs(np.arange(H) - 36)[:, None])
    s.solid[(d <= 20) & (d > 20 - wall)] = 1
    F = s.light(12, lamps=[(48, 36, 4, (20, 20, 20))], bounce=1.0, soak=12).fluence.numpy()[..., 0]
    assert F[d < 14].min() > 5 and F[d > 20].max() < 1e-3


@pytest.mark.parametrize("off", (0, 1))
def test_nor_a_slanted_one(off):
    s = Scene()
    s.albedo[:] = 0.7
    d = abs(np.arange(W) - 48 - off) + abs(np.arange(H) - 36)[:, None]
    s.solid[d == 24] = 1                                            # its pixels touch only at their corners
    F = s.light(12, lamps=[(48, 36, 4, (20, 20, 20))], bounce=1.0, soak=12).fluence.numpy()[..., 0]
    assert F[d < 20].min() > 2 and F[d > 24].max() < 5e-3


@pytest.mark.parametrize("gap", (0, 1, 2, 3))
def test_a_light_close_to_a_thin_wall_stays_on_its_side(gap):
    s = Scene()
    s.solid[:, 50] = 1
    F = s.light(lamps=[(49.5 - gap, 36, 2, (9, 9, 9))]).fluence.numpy()[..., 0]
    assert F[:, :50].max() > 1 and F[:, 51:].max() < 1e-3
    s.emit[34:38, 47 - gap:50 - gap] = 5                            # a flame, too
    F = s.light().fluence.numpy()[..., 0]
    assert F[:, :50].max() > 1 and F[:, 51:].max() < 1e-3
    s.emit[:] = 0
    F = s.light(lamps=[(50.5, 36, 2, (9, 9, 9))]).fluence.numpy()[..., 0]
    assert min(F[36, 45], F[36, 55]) > 0.1                          # but one that hangs on a thin post is seen from both


def test_lamps_shine_as_much_as_they_are_wide():
    s = Scene()
    far = lambda r: s.light(lamps=[(30, 36, r, (5, 5, 5))]).fluence.numpy()[36, 70, 0]
    assert far(0) == far(-2) == 0
    assert far(0.25) == pytest.approx(far(1) / 4, rel=0.02) and far(4) == pytest.approx(far(1) * 4, rel=0.03)
    lf = s.light(lamps=[(48, 36, 5000, (1, 1, 1))])                 # no more work than a picture full of it
    assert 0 < lf.fluence.numpy().max() < 1 and lf._area <= 16384
    with pytest.raises(ValueError):
        lf.lamp(1, 2, 3, (1, 1, 1, 1))


def test_one_bad_frame_does_not_black_out_the_rest():
    s, nan, inf = Scene(), np.nan, np.inf
    s.solid[60:] = 1
    lamp = (48, 30, 4, (1, 1, 1))
    good = s.light(8, lamps=[lamp], bounce=1.0).fluence.numpy()
    for bad in (nan, inf, 1e6, -0.05):
        lf = s.light(bounce=1.0)
        s.emit[20:24, 20:24] = bad
        for a in ((30, 30, 4, (bad, 1, 1)), (bad, 30, 4, (1, 1, 1)), (30, 30, bad, (1, 1, 1)), lamp):
            lf.lamp(*a)
        lf.solve(s.gb)
        assert np.isfinite(lf.fluence.numpy()).all() and np.isfinite(lf.lx.numpy()).all()
        s.emit[:] = 0
        for _ in range(16):
            lf.lamp(*lamp)
            lf.solve(s.gb)
        assert np.allclose(lf.fluence.numpy(), good, atol=2e-3)


def test_faint_glow_casts_no_shadow():
    s = Scene()
    lamp = [(20, 36, 4, (5, 5, 5))]
    clear = -s.light(lamps=lamp).lx.numpy()[36, 80, 0]
    s.emit[:, 40:60] = 0.01
    assert -s.light(lamps=lamp).lx.numpy()[36, 80, 0] > 0.95 * clear


def test_a_gbuffer_of_another_size_is_refused():
    with pytest.raises(ValueError):
        LightField(W + 1, H, "cpu").solve(Scene().gb)


def test_a_moving_light_leaves_nothing_behind():
    s = Scene()
    lf = s.light(lamps=[(20, 36, 4, (5, 5, 5))], bounce=1.0)
    s.albedo[:], s.solid[60:] = 0.5, 1
    for x in (30, 60, 80, 80, 80, 80, 80, 80):
        lf.lamp(x, 36, 4, (5, 5, 5))
        lf.solve(s.gb)
    still = s.light(8, lamps=[(80, 36, 4, (5, 5, 5))], bounce=1.0).fluence.numpy()
    assert np.allclose(lf.fluence.numpy(), still, atol=1e-3 * still.max())
    lf.reset()
    lf.solve(s.gb)
    assert lf.fluence.numpy().max() == 0


def test_soak_lights_the_front_of_a_wall_and_nothing_behind_it():
    s = Scene()
    s.solid[:, 50:80] = 1
    lamp = [(30, 36, 4, (5, 5, 5))]
    F = s.light(lamps=lamp, soak=10).fluence.numpy()[36, :, 0]
    assert F[51] < 1.3 * F[49] and F[51] > F[55] > F[60] > F[66] > 0
    assert F[55] > 0.3 * F[49] and F[70] < 0.1 * F[49]
    assert F[81:].max() < 1e-3 * F[49]
    F0 = s.light(lamps=lamp).fluence.numpy()[36, :, 0]
    assert np.allclose(F[:50], F0[:50]) and F0[55] < 0.01 * F0[49]


def test_soak_skips_what_stands_behind_a_wall():
    s = Scene()
    s.solid[60:], s.solid[:, 48], s.solid[40:60, 58:62] = 1, 1, 1   # a post 9 px behind a thin wall
    F = s.light(lamps=[(30, 50, 4, (5, 5, 5))], soak=12).fluence.numpy()[..., 0]
    assert F[50, 46] > 0.2 and F[42:58, 58:62].max() < 2e-3
    pool = F[66, :46]                                               # and the pool of light in the ground is round, no streak
    assert 26 < pool.argmax() < 34 and pool[20] > 0.6 * pool.max() and pool[38] > 0.6 * pool.max()


def test_scrolling_by_a_pixel_hardly_flickers():
    out = []
    for x in (0, 1):
        s = Scene()
        s.solid[30:, 60 + x:70 + x] = 1
        s.solid[60:] = 1
        out.append(s.light(lamps=[(30 + x, 40, 4, (5, 5, 5))], soak=12).fluence.numpy()[5:-2, 8 + x:-8 + x or None, 0][:, :78])
    a, b = out
    rel = abs(a - b) / (a + 0.01 * a.max())
    assert np.median(rel) < 0.02 and np.percentile(rel, 95) < 0.1


@wp.kernel
def k_sample(a: wp.array2d(dtype=wp.vec3), at: wp.array(dtype=wp.vec2), out: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    out[i] = sample_bilinear(a, at[i][0], at[i][1])


def test_sample_bilinear():
    a = np.zeros((2, 3, 3), np.float32)
    a[..., 0], a[..., 1] = [[0, 1, 2]] * 2, [[0] * 3, [1] * 3]
    at = wp.array([(0.5, 0.5), (1.0, 1.0), (2.5, 1.5), (-9, 9)], dtype=wp.vec2, device="cpu")
    out = wp.zeros(4, dtype=wp.vec3, device="cpu")
    wp.launch(k_sample, 4, [wp.array(a, dtype=wp.vec3, device="cpu"), at, out], device="cpu")
    assert np.allclose(out.numpy()[:, :2], [(0, 0), (0.5, 0.5), (2, 1), (0, 1)])


def test_odd_sizes():
    s = Scene(101, 37)
    lf = s.light(sky=(1, 1, 1), soak=12)
    assert lf.fluence.shape == lf.lx.shape == lf.ly.shape == (37, 101)
    assert np.allclose(lf.fluence.numpy(), 0.5, atol=0.005)
