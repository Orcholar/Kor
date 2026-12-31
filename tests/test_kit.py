"""Bindings, gamepads, saved files and menus: no window, GPU or pad needed."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from kor.canvas import Canvas
from kor.font import add_font
from kor.input import Input, key_label
from kor.menu import Action, Choice, KeyBind, Menu, Slider, Toggle
from kor.pads import Pads
from kor.sound import Mixer, Sound
from kor.sprites import Sheet, SpriteBatch
from kor.store import Settings, Store

DT = 1 / 60


# ── bindings ──
@pytest.fixture
def inp():
    i = Input()
    i.bind("jump", "space", "w", "pad_a")
    i.bind("use", "e", "pad_x")
    i.bind("fire", "mouse_left", "pad_rt")
    return i


def test_labels_follow_the_device_in_use(inp):
    assert inp.label("jump") == "Space" and inp.label("jump", "pad") == "A"
    inp.key_down("pad_x")
    assert inp.label("jump") == "A" and inp.label("fire") == "RT"
    inp.key_down("e")
    assert inp.label("fire") == "Left click"
    assert [key_label(k) for k in ("a", "escape", "pad_start", "pad_l_up", "pad_up", "pad_lb")] == \
        ["A", "Esc", "Start", "L-stick up", "D-pad up", "LB"]
    assert [key_label(k) for k in ("bracketright", "minus", "num_4", "num_add", "pageup", "f5")] == ["]", "-", "Num 4", "Num +", "Page up", "F5"]


def test_rebind_replaces_one_device_and_swaps_a_taken_key(inp):
    inp.rebind("jump", "j")
    assert inp.bindings["jump"] == ("j", "pad_a")
    inp.rebind("use", "j", among=("jump", "use", "fire"))
    assert inp.bindings["use"] == ("j", "pad_x") and set(inp.bindings["jump"]) == {"e", "pad_a"}
    inp.rebind("fire", "j")                                   # not among anything: sharing is allowed
    assert "j" in inp.bindings["use"] and "j" in inp.bindings["fire"]


def test_custom_bindings_survive_json_and_bad_ones_are_skipped(inp):
    inp.rebind("jump", "j")
    saved = json.loads(json.dumps(inp.custom()))
    assert saved == {"jump": ["j", "pad_a"]}
    inp.apply({**saved, "gone": ["x"], "use": 7, "fire": [1]})
    assert inp.bindings["jump"] == ("j", "pad_a") and inp.bindings["use"] == ("e", "pad_x") and "gone" not in inp.bindings
    inp.apply(None)
    assert inp.bindings == inp.defaults


def test_a_heard_key_doesnt_reach_the_game(inp):
    inp.listen()
    inp.key_down("space")
    assert inp.heard == "space" and not inp.pressed("jump") and not inp.listening
    inp.key_up("space")
    inp.end_tick()
    inp.key_down("space")
    assert inp.pressed("jump")


def test_stick_dead_zone_and_reach(inp):
    for raw, want in (((0.1, 0.1), (0, 0)), ((1.0, 0.0), (1, 0)), ((0.6, 0.0), (0.5, 0)), ((1.0, 1.0), (0.7071, 0.7071))):
        inp.sticks["left"] = raw
        assert inp.stick("left") == pytest.approx(want, abs=1e-3)


# ── pads ──
class FakePad:
    """Speaks like pyglet's Controller."""

    def __init__(self, controls=None, broken=False):
        self.device, self.broken, self.on, self.shaken = SimpleNamespace(controls=controls), broken, {}, []

    def open(self):
        if self.broken:
            raise OSError("in use")

    def close(self):
        pass

    def push_handlers(self, **kw):
        self.on.update(kw)

    def remove_handlers(self, **kw):
        self.on.clear()

    def send(self, event, *a):
        self.on[event](self, *a)

    def rumble_play_strong(self, strength, seconds):
        self.shaken.append((strength, seconds))

    def rumble_stop_strong(self):
        self.shaken.append("stop")

    rumble_stop_weak = rumble_stop_strong


class FakeManager:
    def __init__(self, *pads):
        self.pads, self.on = list(pads), {}

    def get_controllers(self):
        return self.pads

    def push_handlers(self, **kw):
        self.on.update(kw)

    def remove_handlers(self, **kw):
        self.on.clear()


@pytest.fixture
def pad(inp):
    p, pads = FakePad(), Pads(inp)
    pads.open(FakeManager(p, FakePad(broken=True)))
    assert pads.pads == [p]
    return p, pads


def test_pad_buttons_triggers_and_sticks_are_keys(inp, pad):
    p, _ = pad
    p.send("on_button_press", "a")
    assert inp.pressed("jump") and inp.device == "pad"
    p.send("on_button_release", "a")
    assert inp.released("jump") and not inp.down("jump")
    p.send("on_trigger_motion", "righttrigger", 0.9)
    assert inp.down("fire")
    p.send("on_stick_motion", "leftstick", (0.0, 1.0))        # pyglet's up is +1, the canvas's is −1
    assert "pad_l_up" in inp.held and inp.stick("left") == (0, -1)


def test_a_moving_stick_makes_the_pad_the_device_in_use_and_a_trembling_one_does_not(inp, pad):
    p, _ = pad
    for x in (0.02, 0.05, 0.15):                              # inside the dead zone
        p.send("on_stick_motion", "rightstick", (x, 0.0))
    assert inp.device == "keys"
    p.send("on_stick_motion", "rightstick", (0.3, 0.0))       # long before it is a key
    assert inp.device == "pad" and not inp.held
    inp.device = "keys"                                       # the mouse moved; the stick is held, more or less still
    for x in (0.31, 0.28, 0.33, 0.30):
        p.send("on_stick_motion", "rightstick", (x, 0.02))
        assert inp.device == "keys"
    p.send("on_stick_motion", "rightstick", (0.5, 0.0))
    assert inp.device == "pad"


def test_a_trembling_stick_presses_once(inp, pad):
    p, _ = pad
    inp.bind("right", "pad_l_right")
    n = 0
    for x in (0.2, 0.52, 0.48, 0.51, 0.4, 0.55, 0.3):
        p.send("on_stick_motion", "leftstick", (x, 0.0))
        n += inp.pressed("right")
        inp.end_tick()
    assert n == 1 and not inp.down("right")


def test_dpad_straight_from_right_to_left(inp):
    """pyglet's XInput vector says "centred" then, though the left button is down."""
    c = {k: SimpleNamespace(value=k == "dpleft") for k in ("dpleft", "dpright", "dpup", "dpdown")}
    p, pads = FakePad(c), Pads(inp)
    pads.open(FakeManager(p))
    p.send("on_dpad_motion", (0.0, 0.0))
    assert inp.held == {"pad_left"}


def test_unplugging_lets_go_and_plugging_in_works_later(inp, pad):
    p, pads = pad
    p.send("on_button_press", "a")
    p.send("on_stick_motion", "leftstick", (1.0, 0.0))
    pads.manager.on["on_disconnect"](p)
    assert not inp.held and inp.stick() == (0, 0) and not pads.pads
    pads.manager.on["on_connect"](p)
    p.send("on_button_press", "a")
    assert inp.down("jump")


def test_pads_rest_while_another_window_is_in_front(inp, pad):
    p, pads = pad
    pads.focus = False
    p.send("on_button_press", "a")
    p.send("on_stick_motion", "leftstick", (1.0, 0.0))
    assert not inp.held and inp.stick() == (0, 0)


def test_rumble_only_for_someone_holding_the_pad(inp, pad):
    p, pads = pad
    pads.rumble(0.5)
    assert not p.shaken
    p.send("on_button_press", "a")
    pads.rumble(0.5, seconds=0.1)
    assert p.shaken == [(0.5, 0.1)]
    pads.close()
    assert "stop" in p.shaken and not pads.pads
    Pads(inp).rumble()                                        # never opened: nothing happens


# ── files ──
def test_store_keeps_the_version_before(tmp_path):
    s = Store("game", tmp_path / "new")
    assert s.load("slot", 5) == 5 and s.names() == []
    s.save("slot", {"n": 1, "name": "Çağrı"})
    s.save("slot", {"n": 2})
    assert s.load("slot") == {"n": 2} and s.names() == ["slot"]
    s.path("slot").write_text('{"n": 2', encoding="utf-8")    # cut short
    assert s.load("slot") == {"n": 1, "name": "Çağrı"}
    s.save("slot", {"n": 3})                                  # the damaged file must not replace the good backup
    s.path("slot").unlink()
    assert s.load("slot")["n"] == 1
    s.delete("slot")
    assert s.load("slot") is None


def test_store_refuses_bad_names_and_data(tmp_path):
    s = Store("game", tmp_path)
    for bad in ("../up", "a/b", "", "c:", "dot."):
        with pytest.raises(ValueError):
            s.save(bad, 1)
    s.save("ok", 1)
    for data in (float("nan"), {1, 2}):
        with pytest.raises((ValueError, TypeError)):
            s.save("ok", data)
    assert s.load("ok") == 1


def test_settings_take_only_what_fits(tmp_path):
    st = Store("game", tmp_path)
    st.save("settings", {"music": 1, "shake": 0, "lives": 2.5, "keys": {"jump": ["j"]}, "old": 9})
    s = Settings(st, music=0.6, shake=True, lives=3, keys={})
    assert (s.music, s.shake, s.lives, s.keys) == (1, True, 3, {"jump": ["j"]}) and not hasattr(s, "old")
    s.music = 0.25
    assert s.save() and Settings(st, music=0.6).music == 0.25
    s.reset()
    s.keys["x"] = 1
    s.reset()
    assert s.music == 0.6 and s.keys == {}
    with pytest.raises(ValueError):
        Settings(st, save=1)


def test_settings_survive_a_disk_that_refuses(tmp_path):
    (tmp_path / "file").write_text("")
    s = Settings(Store("game", tmp_path / "file"), music=0.6)
    assert s.music == 0.6 and s.save() is False


# ── menus ──
@pytest.fixture
def shown():
    """A menu, its input, what it did, and a tick with some keys tapped."""
    inp, obj, did = Input(), SimpleNamespace(music=0.5, shake=True, size=2), []
    inp.bind("jump", "space")
    inp.bind("use", "e")
    sub = Menu("Keys", [KeyBind("Jump", inp, "jump", among=("jump", "use")), Action("Back", lambda: False)])
    m = Menu("Paused", [Action("Go", lambda: did.append("go")), Slider("Music", obj, "music", did.append),
                        Toggle("Shake", obj, "shake"), Choice("Size", obj, "size", [(1, "one"), (2, "two")]),
                        Action("Keys", sub), Action("Resume", lambda: False)], sound=did.append)

    def tick(*keys, seconds=DT, hold=False):
        for k in keys:
            inp.key_down(k)
        for _ in range(max(1, round(seconds / DT))):
            r = m.update(inp, DT)
            inp.end_tick()
        if not hold:
            for k in keys:
                inp.key_up(k)
            inp.end_tick()
        return r
    return m, inp, obj, did, tick, sub


def test_menu_by_keys(shown):
    m, _, obj, did, tick, _ = shown
    assert tick("enter") and did == ["go", "ok"]
    tick("down"), tick("right")
    assert obj.music == 0.6 and did[2:] == ["move", 0.6, "change"]
    tick("down"), tick("enter"), tick("down"), tick("right")
    assert obj.shake is False and obj.size == 1
    tick("s"), tick("pad_down")
    assert tick("pad_a") is False and m.at == 0               # "Resume" closes; next time it starts at the top
    assert tick() is True and tick("escape") is False


def test_a_held_key_repeats_and_a_slider_stops_at_its_end(shown):
    m, _, obj, _, tick, _ = shown
    tick("down")
    tick("right", seconds=0.3)
    assert obj.music == 0.6
    tick("right", seconds=3)
    assert obj.music == 1.0


def test_submenu_and_key_binding(shown):
    m, inp, _, _, tick, sub = shown
    m.at = 4
    tick("enter")
    assert m.child is sub
    tick("enter")
    assert sub.items[0].value() == "press a key"
    tick("e")
    assert inp.bindings == {**inp.bindings, "jump": ("e",), "use": ("space",)} and m.child is sub
    tick("enter")
    assert tick("escape") and inp.bindings["jump"] == ("e",) and m.child is sub   # Esc: keep it, stay here
    assert tick("escape") and m.child is None                 # only the submenu closes


def test_menu_by_mouse(shown):
    m, inp, obj, did, tick, _ = shown
    s = Sheet()
    add_font(s)
    b, cv = SpriteBatch(s.build("cpu"), lit=0), Canvas(320, 180, dev="cpu")

    def draw():
        b.begin()
        m.draw(b, 160, 20)
        b.flush(cv)
    draw()
    row = lambda i: 20 + 26 + Menu.ROW * i + 7
    inp.mouse = (160, row(2))
    tick()
    assert m.at == 0                                          # shown under a resting pointer: no jump
    inp.mouse = (161, row(2))
    tick()
    assert m.at == 2
    tick("down"), tick()
    assert m.at == 3                                          # keys win while the pointer rests
    tick("mouse_left")
    assert m.at == 2 and obj.shake is False
    inp.mouse = (260 - Slider.BAR, row(1))
    tick("mouse_left", hold=True)
    assert obj.music == 0
    inp.mouse = (400, row(4))                                 # dragged off the row and past the end
    tick()
    assert obj.music == 1 and m.at == 1
    inp.key_up("mouse_left")
    tick()
    inp.mouse = (10, 10)
    assert tick("mouse_left") and did.count("ok") == 0
    draw()
    assert cv.color.numpy().max() > 0.9


# ── volume ──
def test_volume_changes_glide():
    m = Mixer(sfx=1.0)
    m.running = True
    m.play(Sound(np.full(3000, 0.5, np.float32)))
    a = m.pull(500)
    m.sfx = 0.0
    b, c = m.pull(500), m.pull(500)
    assert a[-1, 0] == pytest.approx(0.5) and np.abs(np.diff(np.concatenate([a, b, c])[:, 0])).max() < 0.002
    assert not c.any()
