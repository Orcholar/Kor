"""The game layer, on Warp's CPU device: no window, GPU or sound card needed."""

import time

import numpy as np
import pytest
import warp as wp

from kor.app import App, Clock, Game, key_name
from kor.canvas import Canvas
from kor.font import add_font, text, width
from kor.input import Input
from kor.music.core import SR
from kor.particles import Particles
from kor.sound import Mixer, RemoteComposer, Sound
from kor.sprites import PER_TILE, Sheet, SpriteBatch

RED, GREEN = (255, 0, 0, 255), (0, 255, 0, 255)


def solid(h, w, c):
    a = np.zeros((h, w, 4), np.uint8)
    a[:] = c
    return a


@pytest.fixture
def cv():
    return Canvas(64, 48, dev="cpu")


@pytest.fixture
def sheet():
    s = Sheet()
    s.add("red", solid(4, 4, RED), (0, 0))
    s.add("green", solid(4, 4, GREEN), (0, 0))
    two = solid(2, 4, RED)
    two[:, 2:] = GREEN
    s.add("two", two, (2, 2))
    add_font(s)
    return s.build("cpu")


# ── sprites ──
def test_sprites_land_on_exact_pixels_and_later_ones_cover(cv, sheet):
    b = SpriteBatch(sheet)
    b.begin()
    b.draw("red", 14, 14)                                    # across a tile corner
    b.draw("green", 16, 14)
    b.flush(cv)
    c = cv.color.numpy()
    assert (c[14:18, 14:16] == (1, 0, 0)).all() and (c[14:18, 16:20] == (0, 1, 0)).all()
    assert np.count_nonzero(c.sum(2)) == 24


def test_alpha_flash_and_mask(cv, sheet):
    b = SpriteBatch(sheet)
    b.begin()
    b.draw("red", 0, 0, alpha=0.5)
    b.draw("red", 8, 0, flash=1.0, lit=0.0)
    b.flush(cv)
    c, m = cv.color.numpy(), cv.mask.numpy()
    assert np.allclose(c[0, 0], (0.5, 0, 0)) and np.isclose(m[0, 0], 0.5)
    assert np.allclose(c[0, 8], (1, 1, 1)) and m[0, 8] == 0


def test_flip_keeps_the_origin_and_camera_scrolls(cv, sheet):
    b = SpriteBatch(sheet)
    for cam in (0, 10):
        cv.clear()
        b.begin((cam, 0))
        b.draw("two", 20 + cam, 10)
        b.draw("two", 40 + cam, 10, flip=True)
        b.flush(cv)
        c = cv.color.numpy()
        assert (c[8:10, 18:20] == (1, 0, 0)).all() and (c[8:10, 20:22] == (0, 1, 0)).all()
        assert (c[8:10, 38:40] == (0, 1, 0)).all() and (c[8:10, 40:42] == (1, 0, 0)).all()


def test_rotation_quarter_turn(cv, sheet):
    b = SpriteBatch(sheet)
    b.begin()
    b.draw("two", 20, 20, angle=np.pi / 2)                   # clockwise: its right end points down
    b.flush(cv)
    c = cv.color.numpy()
    assert (c[18:20, 20:22] == (1, 0, 0)).all() and (c[20:22, 20:22] == (0, 1, 0)).all()


def test_over_capacity_is_counted_not_fatal(cv, sheet):
    b = SpriteBatch(sheet, capacity=10)
    b.begin()
    for _ in range(15):
        b.draw("red", 0, 0)
    b.flush(cv)
    assert b.dropped == 5 and b.crowded() == 10 <= PER_TILE


def test_sheet_rejects_mistakes(sheet):
    with pytest.raises(RuntimeError):
        sheet.add("late", solid(1, 1, RED))
    s = Sheet()
    with pytest.raises(ValueError):
        s.add("float", np.zeros((2, 2, 4)))
    s.add("a", solid(1, 1, RED))
    with pytest.raises(ValueError):
        s.add("a", solid(1, 1, RED))


def test_regions_do_not_overlap():
    s, rng = Sheet(), np.random.default_rng(1)
    for i in range(80):
        s.add(str(i), solid(int(rng.integers(1, 40)), int(rng.integers(1, 90)), RED))
    at = s.pack(256)
    used = np.zeros(at.shape[:2], int)
    for r in s.regions.values():
        used[r.v:r.v + r.h, r.u:r.u + r.w] += 1
    assert used.max() == 1


def test_text(cv, sheet):
    b = SpriteBatch(sheet)
    b.begin()
    w = text(b, "Hi é", 32, 4, align=0.5)                    # a character the font lacks becomes "?"
    b.flush(cv)
    assert w == width(sheet, "Hi ?") and cv.color.numpy()[4:12].sum() > 0


# ── canvas ──
def test_light_acts_on_masked_pixels_only(cv):
    cv.clear((0.5, 0.5, 0.5), mask=1.0)
    cv.light((0.2, 0.2, 0.2), [(32, 24, 10, 1, 1, 1)], bands=0)
    c = cv.color.numpy()[..., 0]
    assert np.isclose(c[0, 0], 0.1) and c[24, 32] > 0.55
    cv.clear((0.5, 0.5, 0.5), mask=0.0)
    cv.light((0.2, 0.2, 0.2), [(32, 24, 10, 1, 1, 1)], halo=0.0)
    assert np.allclose(cv.color.numpy(), 0.5)


@pytest.mark.parametrize("w,h", [(64, 48), (128, 96), (100, 75), (32, 24)])
def test_present_scales_and_flips(cv, sheet, w, h):
    cv.clear((0.2, 0.4, 0.6))
    b = SpriteBatch(sheet)
    b.begin()
    b.rect(0, 0, 64, 24, (1, 0, 0))                          # top half
    b.flush(cv)
    pix = wp.zeros(w * h, dtype=wp.uint32, device="cpu")
    cv.present(pix, w, h)
    a = pix.numpy().view(np.uint8).reshape(h, w, 4)[::-1]    # bottom row first → top first
    assert (a[0, :, :3] == (255, 0, 0)).all() and (a[-1, :, :3] == (51, 102, 153)).all() and (a[..., 3] == 255).all()


# ── particles ──
def test_particles_move_rest_and_die(cv):
    p = Particles(64)
    p.emit(10, 20, 20, speed=(0, 0), life=(0.5, 0.5), gravity=500, floor=30, color=(1, 1, 1), jitter=0)
    for _ in range(20):
        p.update(1 / 60)
    assert p.alive == 10 and np.allclose(p.pos[:10, 1], 30)
    p.flush(cv)
    assert (cv.color.numpy()[30, 20] == 1).all() and cv.mask.numpy()[30, 20] == 1
    for _ in range(20):
        p.update(1 / 60)
    assert p.alive == 0


# ── input and clock ──
def test_tap_between_ticks_is_seen_once():
    i = Input()
    i.bind("jump", "space")
    i.key_down("space"); i.key_up("space")
    assert i.pressed("jump") and i.released("jump") and not i.down("jump")
    i.end_tick()
    assert not i.pressed("jump")
    i.key_down("space"); i.end_tick(); i.key_down("space")   # auto-repeat
    assert i.down("jump") and not i.pressed("jump")
    i.release_all()
    assert i.released("jump") and not i.down("jump")
    with pytest.raises(KeyError):
        i.down("jmup")


def test_key_names():
    assert [key_name(k) for k in ("A", "_1", "RETURN", "SPACE", "LSHIFT")] == ["a", "1", "enter", "space", "shift"]


def test_clock_gives_the_right_ticks_at_any_frame_rate():
    for fps in (30, 60, 144, 360):
        c = Clock(60)
        assert abs(sum(c.advance(1 / fps) for _ in range(fps * 10)) - 600) <= 1
        assert 0 <= c.alpha <= 1
    c = Clock(60)
    assert c.advance(3.0) == 5 and c.advance(0) == 0         # a stall doesn't snowball


def test_headless_app():
    class G(Game):
        n = 0

        def load(self, app):
            app.input.bind("go", "x")

        def update(self, dt):
            self.n += self.app.input.pressed("go")

        def draw(self, canvas, alpha):
            canvas.clear((1, 1, 1))

    g, app = G(), App(canvas=(16, 16), dev="cpu")
    out = app.headless(g, 10, lambda a, i: (a.input.key_up("x"), a.input.key_down("x")) if i % 2 else None)
    assert g.n == 5 and out.color.numpy().min() == 1


# ── sound ──
class Tone:
    """A composer: constant level, one-second bars."""
    def __init__(self, level=0.5):
        self.level, self.pos = level, 0

    def restart_at(self, pos):
        self.pos = pos

    def next_bar(self):
        info = {"start": self.pos, "length": SR, "kicks": [self.pos]}
        self.pos += SR
        return np.full((SR, 2), self.level, np.float32), info


def wait_ready(m):
    end = time.monotonic() + 30
    while not all(d.engine.ready() for d in m.decks.values()):
        assert time.monotonic() < end, "music never got ready"
        time.sleep(0.01)


def test_mixer_voices_pan_pitch_and_limit():
    m = Mixer(sfx=1.0)
    m.running = True
    m.play(Sound(np.full(100, 0.25)), pan=-1)
    out = m.pull(200)
    assert np.allclose(out[:100, 0], 0.25 * 2 ** 0.5, atol=1e-5) and np.allclose(out[:, 1], 0, atol=1e-6)
    assert (out[100:] == 0).all() and not m.voices
    assert len(Sound(np.zeros(100)).pitched(2.0)) == 50
    for _ in range(50):
        m.play(Sound(np.ones(1000)))
    assert len(m.voices) == m.VOICES and np.abs(m.pull(64)).max() <= 1.0


def test_mixer_crossfades_decks():
    m = Mixer(music=1.0)
    m.add_deck("a", Tone(0.2)); m.add_deck("b", Tone(0.6))
    wait_ready(m)
    m.play_music("a", fade=0.1)
    m.pull(SR // 10)
    assert np.allclose(m.pull(100), 0.2, atol=1e-3)
    m.play_music("b", fade=0.1)
    x = m.pull(SR // 10)
    assert x[0, 0] < 0.21 and x[-1, 0] > 0.59
    info, kick, pos = m.beat()
    assert info["start"] <= pos and kick is not None
    m.close()


def test_remote_composer():
    m = Mixer(music=1.0)
    m.add_deck("a", RemoteComposer(factory=Tone, args=(0.3,)))
    wait_ready(m)
    m.play_music("a", fade=0.001)
    m.pull(1000)
    assert np.allclose(m.pull(100), 0.3, atol=1e-3)
    c = m.decks["a"].engine.c
    m.close()
    assert not c.proc.is_alive()
    assert c.next_bar()[0].shape == (SR, 2)                  # after closing: silence, not an exception


# ── effects ──
def test_flame_stands_on_its_base_and_clips():
    from kor.fx import k_flame
    c = Canvas(64, 48, dev="cpu")
    fx = wp.array([0.0, 1.0], dtype=float, device="cpu")
    fc = wp.array([wp.vec3(1, 0, 0), wp.vec3(1, 1, 0)], dtype=wp.vec3, device="cpu")
    for cx, base in ((32.0, 40.0), (2.0, 5.0), (62.0, 60.0)):  # the last two hang over the edges
        wp.launch(k_flame, dim=(38, 30), device="cpu",
                  inputs=[c.color, cx, base, 20.0, 30.0, 1.0, 3, c.H, c.W, fx, fc, 4])
    a = c.color.numpy()[..., 0]
    assert a[36, 28:36].min() == 1 and a[41:44, 16:48].max() == 0
