"""kor.anim: clips, states, events that fire once, blocks that agree with single animators, springs, tweens."""

import math
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kor.anim import EASE, Animator, AnimatorBlock, Clip, Machine, Spring, Tween, ease


def test_clip_picks_frames_by_their_own_durations():
    c = Clip(["a", "b", "c"], [0.1, 0.3, 0.2])
    assert [c.at(t) for t in (0, 0.09, 0.1, 0.39, 0.4, 0.59, 0.6, 0.71)] == list("aabbccab")
    once = Clip(["a", "b"], 0.1, loop=False)
    assert once.at(5) == "b" and once.done(0.2) and not once.done(0.19) and not c.done(99)
    assert Clip("a").frames == ("a",) and [*c][0] == ("a", "b", "c") and [*c][2] is True
    t = 0.0
    for _ in range(6):                                        # rounding: 6 / 60 must be 0.1
        t += 1 / 60
    assert c.at(t) == "b"


@pytest.mark.parametrize("bad", [dict(frames=[]), dict(frames="ab", durations=0), dict(frames=["a"], durations=[1, 2]),
                                 dict(frames=["a"], durations=math.nan), dict(frames=["a"], events={1: "x"})])
def test_clip_refuses_nonsense(bad):
    with pytest.raises(ValueError):
        Clip(**bad)


def machine():
    m = Machine({"idle": Clip(["i0", "i1"], 0.25),
                 "run": Clip(["r0", "r1", "r2"], [0.1, 0.05, 0.12], events={0: "step", 2: ("step", "dust")}),
                 "hit": Clip(["h0", "h1"], 0.08, loop=False, events={1: "blow"}), "rise": Clip(["u"], 0.11, loop=False)},
                then={"hit": "rise", "rise": "idle"}, least={"run": 0.15})
    m.when("*", "hit", lambda s: s.hurt)
    return m.when("idle", "run", lambda s: s.v > 5).when("run", "idle", lambda s: s.v <= 5)


def test_states_change_by_rule_and_at_the_end():
    a, s = Animator(machine()), NS(hurt=False, v=0)
    assert a.update(0.1, s) == [] and a.state == "idle"
    s.v = 9
    assert a.update(0.1, s) == ["step"] and a.state == "run" and a.frame == "r0"
    s.v = 0
    a.update(0.1, s)
    assert a.state == "run"                                   # not before 0.15 s
    a.update(0.06, s)
    assert a.state == "idle"
    s.hurt = True
    assert a.update(0.01, s) == [] and a.state == "hit"
    s.hurt = False
    assert a.update(0.1, s) == ["blow"] and a.frame == "h1"
    a.update(0.1, s)                                          # 0.2 s in: "rise" began at 0.16, not at this tick
    assert a.state == "rise" and a.t == pytest.approx(0.04)
    a.update(0.1, s)
    assert a.state == "idle" and a.t == pytest.approx(0.03)


def test_an_event_fires_once_whatever_the_ticks():
    c = {"run": machine().clips["run"]}
    for dt in (1 / 360, 1 / 60, 0.07, 0.27, 1.0):
        a, got = Animator(Machine(c)), []
        for _ in range(round(27 / dt)):
            got += a.update(dt)
        t = round(27 / dt) * dt
        due = sum(k * 0.27 <= t + 1e-6 for k in range(200)), sum(k * 0.27 + 0.15 <= t + 1e-6 for k in range(200))
        assert (got.count("step"), got.count("dust")) == (sum(due), due[1]), dt


def test_a_one_shot_without_a_follower_fires_once_and_stays():
    a = Animator(Machine({"hit": Clip(["a", "b"], 0.1, False, {0: "x", 1: "y"})}))
    assert a.update(5.0) == ["x", "y"] and a.update(5.0) == [] and a.done and a.frame == "b"
    a.play("hit")
    assert a.update(0.0) == ["x"]
    a.play("hit", ahead=0.15)
    assert a.update(0.1) == []                                # both lay before


@pytest.mark.parametrize("seed", range(4))
def test_block_does_what_single_animators_do(seed):
    rng, n, m = np.random.default_rng(seed), 40, machine()
    block, singles = AnimatorBlock(m, n), [Animator(m) for _ in range(n)]
    shown = np.full(n, -1), np.full(n, np.nan)                # what a renderer that follows `changed` knows
    for _ in range(150):
        dt = float(rng.choice([1 / 60, 0.03, 0.4]))
        s = NS(hurt=rng.random(n) < 0.05, v=np.where(rng.random(n) < 0.5, 9, 0))
        fired = block.update(dt, s)
        want = {}
        for i, a in enumerate(singles):
            for e in a.update(dt, NS(hurt=s.hurt[i], v=s.v[i])):
                want.setdefault(e, []).append(i)
        assert {k: sorted(v.tolist()) for k, v in fired.items()} == want
        assert block.state.tolist() == [a.id for a in singles]
        assert np.allclose(block.start, [a.start for a in singles])
        for known, now in zip(shown, (block.state, block.start)):
            known[block.changed] = now[block.changed]
            assert np.array_equal(known, now)


def test_block_slots_can_be_free_and_start_out_of_step():
    b = AnimatorBlock(machine(), 5, active=False)
    s = NS(hurt=np.ones(5, bool), v=np.zeros(5))
    assert b.update(1.0, s) == {} and (b.state == -1).all() and not len(b.changed)
    b.play([1, 3], "run", ahead=[0.0, 0.2])
    s.hurt[:] = False
    s.v[:] = 9
    assert {k: v.tolist() for k, v in b.update(0.0, s).items()} == {"step": [1]} and b.changed.tolist() == [1, 3]
    assert {k: v.tolist() for k, v in b.update(0.08, s).items()} == {"step": [3]}
    b.stop(np.arange(5) == 3)
    b.update(1.0, s)
    assert b.state.tolist() == [-1, 1, -1, -1, -1] and b.changed.tolist() == [3]
    b.play([], "run")                                         # nobody is somebody too


def test_a_start_that_lies_ahead_fires_nothing_early():
    c = Clip(["a", "b"], 0.1, events={0: "x", 1: "y"})
    a, b = Animator(Machine({"s": c})), AnimatorBlock(Machine({"s": c}), 1)
    a.play("s", ahead=-0.35)
    b.play([0], "s", ahead=-0.35)
    c.become(c.with_())                                       # (nor after an edit)
    for want in ([], [], [], ["x"], ["y"], ["x"]):
        assert a.update(0.1) == want and [*b.update(0.1)] == want


def test_a_clip_edited_live_goes_on_without_firing_twice():
    c = Clip(["a", "b"], [0.1, 0.4], events={1: "x"})
    a, b = Animator(Machine({"s": c})), AnimatorBlock(Machine({"s": c}), 2)
    assert a.update(0.2) == ["x"] and b.update(0.2)["x"].tolist() == [0, 1]
    c.become(Clip(["a", "b", "c"], [0.1, 0.2, 0.2], events={0: "w", 1: "x", 2: "y"}))   # (w lies in the past)
    assert a.update(0.05) == [] and b.update(0.05) == {}
    assert a.update(0.1) == ["y"] and b.update(0.1)["y"].tolist() == [0, 1] and a.frame == "c"


def test_one_step_a_tick_and_no_state_leads_to_itself():
    always = lambda s: np.ones(2, bool) if s is None else True
    m = Machine({"a": Clip("a"), "b": Clip("b")}).when("*", "a", always).when("*", "b", always)
    a, b = Animator(m), AnimatorBlock(m, 2)
    for want in ("b", "a", "b"):
        a.update(0.1, 0)
        b.update(0.1)
        assert a.state == want and [m.names[i] for i in b.state] == [want] * 2 and a.t == 0


def test_machine_refuses_what_could_never_happen():
    with pytest.raises(ValueError):
        Machine({"a": Clip("a"), "b": Clip("b")}, then={"a": "b"})   # a loops
    with pytest.raises(KeyError):
        machine().when("nowhere", "run", bool)


@pytest.mark.parametrize("damping", [0.2, 1.0, 1.8])
def test_spring_follows_its_equation_at_any_tick_rate(damping):
    a, b = Spring(1.0, 0.0, 2.0, damping), Spring(np.array([1.0, 3.0]), 0.0, 2.0, damping)
    x, v, w, h = 1.0, 0.0, math.tau * 2, 1e-5
    for _ in range(30000):                                    # 0.3 s in tiny steps
        v += (-w * w * x - 2 * damping * w * v) * h
        x += v * h
    for _ in range(3):
        a.update(0.1)
    for _ in range(100):
        b.update(0.003)
    assert a.value == pytest.approx(x, abs=2e-3) and b.value == pytest.approx([x, 3 * x], abs=6e-3)
    for _ in range(50):
        a.update(10.0)
    assert a.value == pytest.approx(0) and a.kick(5).update(0.05) > 0


def test_easings_begin_at_0_and_end_at_1():
    t = np.linspace(0, 1, 101)
    for name in EASE:
        y = ease(name, t)
        assert abs(y[0]) < 1e-9 and abs(y[-1] - 1) < 1e-9, name
        assert np.abs(np.diff(y)).max() < 0.2, name           # no jumps
        assert ease(name, -1) == pytest.approx(0) and ease(name, 7) == pytest.approx(1)
    assert ease("out_quad", 0.5) == 0.75 and ease("in_out_cubic", 0.25) == pytest.approx(0.0625)


def test_tween():
    w = Tween((0, 10), (10, 0), 1.0, "linear", delay=0.5)
    assert w.update(0.25).tolist() == pytest.approx([0, 10]) and not w.done
    assert w.update(0.75) == pytest.approx([5, 5])
    assert w.update(9).tolist() == [10, 0] and w.done
    with pytest.raises(ValueError):
        Tween(0, 1, 1, "sideways")
