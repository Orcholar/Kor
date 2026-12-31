"""kor.aseprite, kor.assets and kor.shaders on the CPU device. The files are made here by aseprite.write(); the reader was
also compared with pictures that Aseprite itself exported (see the comment at CASES)."""

import gc
import itertools
import json
import os
import re
import struct
import sys
import threading
import time
import types
import weakref

import numpy as np
import pytest
from PIL import Image

from kor import aseprite as ase
from kor.assets import AssetError, Assets, read_wav, resample
from kor.sprites import Sheet

RED, GREEN, BLUE, WHITE, NONE = (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255), (255, 255, 255, 255), (0, 0, 0, 0)


def block(h, w, c):
    a = np.zeros((h, w, len(c)), np.uint8)
    a[:] = c
    return a


def make(size=(4, 4), layers=("a",), cels=(), **kw):
    return ase.read(ase.write(None, size, layers, cels, **kw))


# ── aseprite ──
def test_layers_groups_visibility_and_cels_over_the_edge():
    a = make(layers=[{"name": "back"}, {"name": "g", "kind": ase.GROUP, "visible": False}, {"name": "in", "level": 1},
                     {"name": "hidden", "visible": False}, {"name": "top"}],
             cels=[dict(layer=0, pixels=block(4, 4, RED)), dict(layer=2, pixels=block(4, 4, GREEN)),
                   dict(layer=3, pixels=block(4, 4, GREEN)), dict(layer=4, x=-1, y=3, pixels=block(3, 3, BLUE))])
    p = a.image(0)
    assert (p[3, :2] == BLUE).all() and (p[:3] == RED).all() and (p[3, 2:] == RED).all()
    assert [la.parent for la in a.layers] == [-1, -1, 1, -1, -1]


def test_opacity_of_layer_cel_and_group():
    a = make((1, 1), [{"name": "b"}, {"name": "g", "kind": ase.GROUP, "opacity": 128}, {"name": "x", "level": 1},
                      {"name": "y", "level": 1}],
             [dict(layer=0, pixels=block(1, 1, (0, 0, 0, 255))), dict(layer=2, pixels=block(1, 1, WHITE)),
              dict(layer=3, pixels=block(1, 1, (100, 100, 100, 255)))], flags=3)
    assert abs(int(a.image(0)[0, 0, 0]) - 50) <= 1            # the group as one picture: nothing of x shines through
    a = make((1, 1), [{"name": "a", "opacity": 128}], [dict(pixels=block(1, 1, RED), opacity=128)])
    assert a.image(0)[0, 0].tolist() == [255, 0, 0, 64]
    a = make((1, 1), "ab", [dict(pixels=block(1, 1, RED)), dict(layer=1, pixels=block(1, 1, (0, 0, 255, 51)))])
    assert a.image(0)[0, 0].tolist() == [204, 0, 51, 255]


# With pictures from Aseprite (the test data of the Rust crate `asefile`: all depths, tilemaps, links, 19 blend modes with partial
# transparency) this reader was equal, and ±4 in under 0.05 % of the pixels where blending is involved (its integer rounding).
CASES = {1: (59, 20, 78), 2: (191, 130, 222), 4: (100, 50, 100), 5: (150, 100, 200), 10: (50, 50, 100), 16: (250, 150, 255),
         17: (50, 0, 100)}


@pytest.mark.parametrize("mode", CASES)
def test_blend_modes(mode):
    under, over = np.array([[[150, 50, 200, 255]]], np.uint8), np.array([[[100, 100, 100, 255]]], np.uint8)
    a = make((1, 1), ["b", {"name": "s", "blend": mode}], [dict(layer=0, pixels=under), dict(layer=1, pixels=over)])
    assert np.abs(a.image(0)[0, 0, :3] - np.array(CASES[mode], int)).max() <= 1
    alone = make((1, 1), [{"name": "s", "blend": mode}], [dict(pixels=over)])
    assert alone.image(0)[0, 0].tolist() == [100, 100, 100, 255]   # with nothing below, a mode does nothing


def test_grayscale_and_indexed():
    a = make((2, 1), depth=16, cels=[dict(pixels=np.array([[[80, 255], [10, 7]]], np.uint8))])
    assert a.image(0).tolist() == [[[80, 80, 80, 255], [10, 10, 10, 7]]]
    pal = np.array([RED, GREEN, (0, 0, 255, 100)], np.uint8)
    ix = np.array([[0, 1, 2]], np.uint8)
    a = make((3, 1), depth=8, palette=pal, cels=[dict(pixels=ix)])
    assert a.image(0)[0].tolist() == [[0, 0, 0, 0], [*GREEN], [0, 0, 255, 100]]   # index 0 is the transparent one …
    a = make((3, 1), [{"name": "bg", "background": True}], depth=8, palette=pal, cels=[dict(pixels=ix)])
    assert a.image(0)[0, 0].tolist() == [*RED]                # … but not on a background


def test_linked_and_raw_cels_and_z_index():
    d = ase.write(None, (2, 2), ["a", "b"], [dict(frame=0, x=1, pixels=block(1, 1, RED)), dict(frame=2, link=0),
                                             dict(frame=0, layer=1, x=1, pixels=block(1, 1, BLUE), z=-1)],
                  (100, 50, 100), compress=False)
    a = ase.read(d)
    assert a.durations == [0.1, 0.05, 0.1] and not a.image(1).any() and a.image(2)[0, 1].tolist() == [*RED]
    assert a.image(0)[0, 1].tolist() == [*RED]                # b steps back behind a


def test_tilemap_with_flips():
    tile = np.zeros((2, 2, 2, 4), np.uint8)
    tile[1, 0, 0], tile[1, 0, 1] = RED, GREEN                 # red, green over nothing
    x, y, d = 1 << 31, 1 << 30, 1 << 29
    a = make((8, 2), [{"name": "t", "kind": ase.TILEMAP, "tileset": 0}], tilesets=[tile],
             cels=[dict(tiles=np.array([[1, 1 | x, 1 | y, 1 | d]], np.uint32))])
    p = a.image(0)
    look = lambda c: ["".join({RED: "r", GREEN: "g", NONE: "."}[tuple(q)] for q in row) for row in c.tolist()]
    assert look(p) == ["rggr..r.", "....rgg."]


def test_tags_run_in_their_direction():
    t = lambda way, n=0, last=3: ase.Tag("t", 1, last, way, n).frames()
    assert t("forward") == ([1, 2, 3], True) and t("reverse") == ([3, 2, 1], True)
    assert t("pingpong") == ([1, 2, 3, 2], True) and t("pingpong_reverse") == ([3, 2, 1, 2], True)
    assert t("forward", 2) == ([1, 2, 3, 1, 2, 3], False) and t("reverse", 1) == ([3, 2, 1], False)
    assert t("pingpong", 1) == ([1, 2, 3], False) and t("pingpong", 3) == ([1, 2, 3, 2, 1, 2, 3], False)
    assert t("pingpong", 0, 1) == ([1], True) and t("pingpong", 0, 2) == ([1, 2], True)


def test_pivots_user_data_and_materials():
    a = make(layers=[{"name": "body", "text": "of the hero"}, {"name": " Glow ", "visible": False}],
             cels=[dict(pixels=block(4, 4, RED), text="step"), dict(layer=1, x=1, y=1, pixels=block(1, 1, WHITE)),
                   dict(frame=1, pixels=block(1, 1, RED))],
             durations=(100, 100), tags=[dict(name="x", first=0, last=0, text="A"), dict(name="y", first=1, last=1, text="B")],
             slices=[dict(name="box", keys=[(0, 0, 0, 2, 2, (0, 0))]),
                     dict(name="Pivot", keys=[(0, 1, 1, 2, 2, (2, 3)), (1, 0, 0, 1, 1, (0, 1))])])
    assert a.layers[0].text == "of the hero" and [t.text for t in a.tags] == ["A", "B"]
    assert a.notes(0) == ["step"] and a.notes(1) == []
    assert a.pivot(0) == (2, 3) and a.pivot(1) == (0, 1)
    assert (a.image(0) == RED).all()                          # maps never show, and their eye doesn't matter
    g = a.material("glow", 0)
    assert g[1, 1].tolist() == [*WHITE] and g[..., 3].sum() == 255 and a.material("solid", 0) is None
    assert not a.material("glow", 1).any()


def test_damaged_files_say_so():
    noise = np.random.default_rng(0).integers(0, 255, (4, 4, 4), np.uint8)
    good = ase.write(None, (4, 4), ["a"], [dict(pixels=noise)], tags=[dict(name="t", first=0, last=0)])
    for bad in (b"", b"hello" * 50, good[:-1], good[:200], b"\0\0\0\0" + good[4:200], good[:10] + b"\0\0" + good[12:]):
        with pytest.raises(ase.AseError):
            ase.read(bad)
    tiles = ase.write(None, (4, 4), [{"name": "t", "kind": ase.TILEMAP}], tilesets=[noise[None]],
                      cels=[dict(tiles=np.zeros((1, 1), np.uint32))])
    with pytest.raises(ase.AseError, match="impossible size"):   # (before it takes the memory for 65535 × 65535 tiles)
        ase.read(tiles.replace(struct.pack("<HHHI", 1, 1, 32, 0x1FFFFFFF), struct.pack("<HHHI", 65535, 65535, 32, 0x1FFFFFFF)))
    rng = np.random.default_rng(1)
    for _ in range(400):                                      # any other damage: AseError or some picture, nothing else
        b = bytearray(good)
        b[rng.integers(16, len(b))] = rng.integers(256)
        try:
            ase.read(b).image(0)
        except ase.AseError:
            pass


# ── the folder ──
TIMES = itertools.count(10 ** 18, 10 ** 9)


def saved(path):
    """Gives a file a time of its own: file times step by some ms, and tests save faster than any artist."""
    t = next(TIMES)
    os.utime(path, ns=(t, t))


def png(path, a):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(a).save(path)
    saved(path)


def wav(path, a, sr=44100):
    pcm = (np.asarray(a) * 32767).astype("<i2").tobytes()
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, sr, 2 * sr, 2, 16)
                + b"data" + struct.pack("<I", len(pcm)) + pcm)
    saved(path)


def hero(path, color=RED, n=3, tags=(dict(name="run", first=1, last=2),)):
    ase.write(path, (6, 8), ["body", "glow", "solid"],
              [c for i in range(n) for c in (
                  dict(frame=i, x=2, y=3, pixels=block(5, 2, color), text="step, dust" if i == 2 else ""),
                  dict(frame=i, layer=1, x=2, y=3, pixels=block(1, 1, GREEN)),
                  dict(frame=i, layer=2, x=2, y=3, pixels=block(5, 2, (128, 128, 128, 255))))],
              [100, 200, 50, 70, 80][:n], tags)
    saved(path)


@pytest.fixture
def art(tmp_path):
    d = str(tmp_path)
    hero(f"{d}/hero.aseprite")
    grid = np.concatenate([block(3, 2, c) for c in (RED, GREEN, BLUE, NONE)], 1)
    png(f"{d}/fx/spark.png", grid)
    png(f"{d}/fx/spark.normal.png", block(3, 8, (255, 128, 128, 255)))
    with open(f"{d}/fx/spark.json", "w") as f:
        json.dump({"frame": [2, 3], "count": 3, "durations": 0.05, "origin": [1, 1], "gloss": 0.5, "loop": False, "clips": {
            "back": [2, 1, 0], "blink": {"frames": [0, 1], "durations": [0.1, 0.4], "events": {"1": "ping"}}}}, f)
    png(f"{d}/fx/one.png", block(3, 4, BLUE))
    wav(f"{d}/hit.wav", np.sin(np.arange(441) / 9) * 0.5)
    open(f"{d}/notes.txt", "w").close()
    return d


def pixels(sheet, name):
    r = sheet[name]
    return (sheet.atlas.numpy()[r.v:r.v + r.h, r.u:r.u + r.w] * 255 + 0.5).astype(int)


def test_names_clips_and_materials(art):
    a = Assets(art, draw=lambda s: (s.add("coded", block(2, 2, GREEN)), s.add("fx/one", block(9, 9, GREEN))))
    s = a.sheet("cpu")
    assert {*a.clips} == {"hero", "hero/run", "fx/spark", "fx/spark/back", "fx/spark/blink", "fx/one"} and [*a.sounds] == ["hit"]
    run = a.clips["hero/run"]
    assert run.frames == ("hero/1", "hero/2") and run.durations == (0.2, 0.05)
    assert run.loop and run.events == {1: ("step", "dust")}
    assert a.clips["fx/spark/blink"].events == {1: ("ping",)} and a.clips["fx/spark/back"].frames[0] == "fx/spark/2"
    assert not a.clips["fx/spark"].loop and a.clips["fx/spark"].length == pytest.approx(0.15)
    assert "fx/spark/3" not in s.regions
    assert (pixels(s, "fx/spark/1") == GREEN).all() and (pixels(s, "coded") == GREEN).all()
    assert (pixels(s, "fx/one") == BLUE).all()                # the file wins over the code
    r = s["hero/1"]                                           # 6×8 with a 2×5 body: cut, and the feet stay where they were
    assert (r.w, r.h, r.ox, r.oy) == (2, 5, 1, 5) and (s["fx/spark/0"].ox, s["hero"].w) == (1, 2)
    colour, matter, glow = (x.numpy() for x in s.surfaces())
    assert glow[r.v, r.u].tolist()[:3] == [0, 1, 0] and not glow[r.v + 1, r.u].any()
    assert matter[r.v + 2, r.u, 3] == pytest.approx(128 / 255, abs=1e-3)
    q = s["fx/spark/0"]
    assert matter[q.v, q.u].tolist() == pytest.approx([1, 0, 0.5, 0], abs=0.01)


def test_a_flame_drawn_only_on_the_glow_layer_is_seen(tmp_path):
    flame = np.array([[(255, 200, 0, 128), NONE]], np.uint8)
    ase.write(tmp_path / "f.ase", (2, 1), ["body", "glow"], [dict(layer=1, pixels=flame)])
    s = Assets(tmp_path).sheet("cpu")
    assert pixels(s, "f").tolist() == [[[255, 200, 0, 128]]] and s.surfaces()[2].numpy()[s["f"].v, s["f"].u, 0] == 1


def test_the_origin_is_the_pivot_unless_the_json_says_otherwise(tmp_path):
    ase.write(tmp_path / "a.ase", (4, 4), ["a"], [dict(x=1, y=1, pixels=block(3, 3, RED))],
              slices=[dict(name="s", keys=[(0, 0, 0, 1, 1, (2, 3))])])
    r = Assets(tmp_path).sheet("cpu")["a"]
    assert (r.ox, r.oy) == (1, 2)
    (tmp_path / "a.json").write_text('{"origin": [0, 0]}')
    r = Assets(tmp_path).sheet("cpu")["a"]
    assert (r.ox, r.oy) == (-1, -1)
    r = Assets(tmp_path, trim=False).sheet("cpu")["a"]
    assert (r.ox, r.oy, r.w) == (0, 0, 4)


def test_defaults_hold_for_a_folder_and_those_below(tmp_path):
    (tmp_path / "trees" / "old").mkdir(parents=True)
    for name in ("a", "trees/b", "trees/old/c"):
        Image.fromarray(block(4, 4, RED)).save(tmp_path / f"{name}.png")
    (tmp_path / "defaults.json").write_text('{"solid": 0.5, "gloss": 0.25}')
    (tmp_path / "trees/defaults.json").write_text('{"solid": 0.1, "normal": "auto"}')
    (tmp_path / "trees/old/c.json").write_text('{"solid": 0.9}')
    a = Assets(tmp_path)
    extras = lambda n: a.pictures[n].sprites[0][3]
    assert extras("a") == {"solid": 0.5, "gloss": 0.25} and extras("trees/b") == {"solid": 0.1, "normal": "auto"}
    assert extras("trees/old/c") == {"solid": 0.9, "normal": "auto"} and set(a.pictures) == {"a", "trees/b", "trees/old/c"}
    (tmp_path / "trees/defaults.json").write_text('{"solid": 0.25, "origin": [0, 0]}')
    assert set(a.poll(now=True)) == {"trees/b", "trees/old/c"} and extras("trees/b") == {"solid": 0.25}


def test_wrong_files_are_named(art):
    def refused(match):
        with pytest.raises(AssetError, match=match):
            Assets(art)
    with pytest.raises(AssetError, match="no folder"):
        Assets(art + "/nowhere")
    for text, match in (('{"orign": [1, 2]}', "spark.*orign"), ('{"frame": [3, 3]}', "can't be cut"),
                        ('{"count": 9, "frame": [2, 3]}', "count"),
                        ('{"clips": {"a": [0, 7]}}', "clip 'a'"), ("{", "spark"), ('{"clips": {"a": {"looop": 1}}}', "looop"),
                        ('{"normal": "green"}', '"normal" is "green", but must be "auto"'), ('{"gloss": "wet"}', "gloss"),
                        ('{"solid": [1, 2]}', "solid"), ('{"glow_strength": NaN}', "glow_strength"),
                        ('{"origin": [1]}', "origin"),
                        ('{"frame": [2.0, 3]}', "whole pixels"), ('{"loop": "no"}', "loop"), ('{"clips": []}', "clips"),
                        ('{"clips": {"a": {"frames": [0], "durations": "x"}}}', "clip 'a'.*durations"),
                        ('{"frame": [2, 3], "clips": {"1": [0]}}', "frame's number")):
        with open(f"{art}/fx/spark.json", "w") as f:
            f.write(text)
        refused(match)
    os.remove(f"{art}/fx/spark.json")
    png(f"{art}/fx/spark.normal.png", block(1, 1, RED))
    refused("normal.png is 1×1")
    os.remove(f"{art}/fx/spark.normal.png")
    png(f"{art}/hero/run.png", block(1, 1, RED))
    refused("both make 'hero/run'")
    os.rename(f"{art}/hero/run.png", f"{art}/hero/1.png")
    refused("both make 'hero/1'")
    os.remove(f"{art}/hero/1.png")
    png(f"{art}/white.png", block(1, 1, RED))
    refused("white")
    os.remove(f"{art}/white.png")
    Assets(art)


def test_live_reload_keeps_names_clips_and_sheets(art, capsys):
    a = Assets(art)
    s, mine, told = a.sheet("cpu"), Sheet(), []
    a.fill(mine).build("cpu")
    a.on_reload(told.append)
    run, hit, version = a.clips["hero/run"], a.sounds["hit"], s.version
    assert a.poll(now=True) == [] and s.version == version
    hero(f"{art}/hero.aseprite", BLUE, 4, [dict(name="run", first=1, last=3), dict(name="jump", first=0, last=0)])
    wav(f"{art}/hit.wav", np.zeros(77))
    png(f"{art}/new/door.png", block(5, 5, GREEN))
    assert sorted(a.poll(now=True)) == ["hero", "hit", "new/door"] and len(told) == 1
    assert a.clips["hero/run"] is run and len(run.frames) == 3 and "hero/jump" in a.clips
    assert a.sounds["hit"] is hit and len(hit.data) == 77
    for q in (s, mine):
        assert (pixels(q, "hero/3")[1:] == BLUE).all() and (pixels(q, "new/door") == GREEN).all()
    assert s.version == version + 1                           # one build for all three
    with open(f"{art}/fx/spark.json", "w") as f:              # a file beside the picture counts too
        json.dump({"frame": [4, 3]}, f)
    assert a.poll(now=True) == ["fx/spark"] and s["fx/spark/0"].w == 4
    png(f"{art}/hero/run.png", block(1, 1, GREEN))            # its name is taken: refused, and nothing else suffers
    for _ in range(20):                                       # (for so long that it isn't tried any more)
        assert a.poll(now=True) == [] and len(run.frames) == 3 and len(a.errors) == 1
    assert "both make" in capsys.readouterr().err
    os.remove(f"{art}/hero.aseprite")                         # deleted: goes on as it was, but its names are free …
    assert a.poll(now=True) == ["hero/run"] and run.frames == ("hero/run",) and not a.errors
    assert (pixels(s, "hero/3")[1:] == BLUE).all()
    os.remove(f"{art}/hero/run.png")
    a.poll(now=True)
    hero(f"{art}/hero.aseprite", RED)
    assert a.poll(now=True) == ["hero"] and (pixels(s, "hero/3")[1:] == BLUE).all() and (pixels(s, "hero/2")[1:] == RED).all()
    assert a.sheet("cpu").anim_names["hero/run"] == s.anim_names["hero/run"] == ["hero/1", "hero/2"]
    assert capsys.readouterr().err == ""


def test_a_name_is_free_once_its_file_no_longer_makes_it(art, capsys):
    a = Assets(art)
    png(f"{art}/hero/run.png", block(1, 1, GREEN))
    for _ in range(20):
        assert a.poll(now=True) == [] and a.errors
    hero(f"{art}/hero.aseprite", RED, tags=())                # (the tag "run" is gone)
    a.poll(now=True)
    a.poll(now=True)
    assert a.clips["hero/run"].frames == ("hero/run",) and not a.errors


def test_poll_never_waits_for_the_thread_that_reads(art, monkeypatch):
    a, reading, go = Assets(art), threading.Event(), threading.Event()
    s, read, version = a.sheet("cpu"), a._read, 0
    version = s.version

    def slow(kind, name, files):
        if name == "new/b":
            reading.set()
            go.wait(5)
        return read(kind, name, files)
    monkeypatch.setattr(a, "_read", slow)
    for name in "abc":
        png(f"{art}/new/{name}.png", block(2, 2, RED))
    t = threading.Thread(target=a._look)                      # what the watcher does
    t.start()
    assert reading.wait(5) and a._news                        # one file is read, the second takes long …
    a.every = 99.0                                            # (its own watcher, which poll() starts, stays out of this)
    start = time.perf_counter()
    assert a.poll() == [] and time.perf_counter() - start < 1
    go.set()
    t.join()
    assert a.poll() == ["new/a", "new/b", "new/c"] and s.version == version + 1   # … and the atlas is built once
    a.close()


def test_a_sheet_the_game_dropped_is_forgotten(art):
    a = Assets(art)
    kept, dropped = a.sheet("cpu"), weakref.ref(a.sheet("cpu"))
    gc.collect()
    assert dropped() is None
    png(f"{art}/fx/one.png", block(2, 2, RED))
    a._look()
    png(f"{art}/fx/one.png", block(3, 3, BLUE))               # saved again before the game looked: told once
    assert a.poll(now=True) == ["fx/one"] and (pixels(kept, "fx/one") == BLUE).all()


@pytest.mark.parametrize("name", ["hero.aseprite", "fx/one.png", "hit.wav", "fx/spark.json"])
def test_a_half_saved_file_changes_nothing_until_it_is_whole(art, name, capsys):
    a = Assets(art)
    s, path = a.sheet("cpu"), f"{art}/{name}"
    before, version, clip = s.atlas, s.version, a.clips["hero"].frames
    if name.endswith("json"):
        whole = b'{"frame": [2, 3], "durations": 9}'
    else:
        with open(path, "rb") as f:
            whole = f.read()
    for part in (0, len(whole) // 2, len(whole) - 1):
        with open(path, "wb") as f:
            f.write(whole[:part])
        assert a.poll(now=True) == [] and a.poll(now=True) == [] and len(a.errors) == 1
        assert s.atlas is before and s.version == version and a.clips["hero"].frames == clip
        assert len(a.sounds["hit"].data) == 441
    assert name.split("/")[-1].split(".")[0] in capsys.readouterr().err
    with open(path, "wb") as f:
        f.write(whole)
    os.utime(path, (1e9, 1e9))                                # (clocks are coarse: it could look like the first one)
    assert len(a.poll(now=True)) == 1 and not a.errors


def test_the_folder_is_watched_in_the_background(art):
    a = Assets(art, every=0.01)
    a.poll()
    thread = a._thread
    png(f"{art}/fx/one.png", block(1, 1, RED))
    end = time.monotonic() + 5
    while not (got := a.poll()) and time.monotonic() < end:
        time.sleep(0.005)
    assert got == ["fx/one"]
    del a
    gc.collect()
    thread.join(5)
    assert not thread.is_alive()                              # nobody needs it any more


def test_reloaded_pictures_show_through_actors(art):
    from kor.actors import Actors
    from kor.gbuffer import GBuffer
    a, g = Assets(art), GBuffer(16, 16, "cpu")
    actors = Actors(a.sheet("cpu"), 8, clips=a.clips)
    a.on_reload(lambda names: actors.set_clips(a.clips))
    actors.add("hero/run", 8, 10, start=0.0)
    for color, want in ((None, (1, 0, 0)), (BLUE, (0, 0, 1))):
        if color:
            hero(f"{art}/hero.aseprite", color)
            assert a.poll(now=True) == ["hero"]
        g.wipe()
        actors.flush(g, t=0.21)
        assert g.g.albedo.numpy()[9, 8].tolist() == pytest.approx(want)


# ── sounds ──
def test_wav_formats(tmp_path):
    x = np.array([[0.5, -0.5], [-1.0, 0.25]])
    raw = {(1, 8): ((x * 128 + 128).astype(np.uint8)).tobytes(), (1, 16): (x * 32768).astype("<i2").tobytes(),
           (1, 24): b"".join(int(v * (1 << 23)).to_bytes(3, "little", signed=True) for v in x.ravel()),
           (1, 32): (x * 2.0 ** 31).astype("<i4").tobytes(), (3, 32): x.astype("<f4").tobytes(),
           (3, 64): x.astype("<f8").tobytes()}
    for (fmt, bits), body in raw.items():
        head = struct.pack("<HHIIHH", fmt, 2, 8000, 0, bits // 4, bits)
        ext = struct.pack("<HHIIHH", 0xFFFE, 2, 8000, 0, bits // 4, bits) + struct.pack("<HHIH14x", 22, bits, 3, fmt)
        for h in (head, ext):
            w = b"RIFF\0\0\0\0WAVELIST\3\0\0\0abc\0fmt " + struct.pack("<I", len(h)) + h
            w += b"data" + struct.pack("<I", len(body)) + body
            a, sr = read_wav(w)
            assert sr == 8000 and np.allclose(a, x, atol=1e-6), (fmt, bits)
    unfinished = w[:-len(body) - 4] + bytes(4) + body         # its length is written last
    for bad in (b"", b"RIFF1234WAVE", w[:-1], w.replace(b"\xfe\xff\2\0", b"\2\0\2\0"), unfinished):
        with pytest.raises(AssetError):
            read_wav(bad)


def test_resampling_keeps_pitch_and_level():
    t = np.arange(4800) / 48000
    y = resample(np.sin(2 * np.pi * 1000 * t), 48000, 44100)
    assert len(y) == 4410 and np.abs(y - np.sin(2 * np.pi * 1000 * np.arange(4410) / 44100))[100:-100].max() < 0.01
    y = resample(np.sin(2 * np.pi * 23000 * t), 48000, 44100)
    assert np.abs(y[100:-100]).max() < 0.02                   # above what 44.1 kHz can hold: gone, not folded down


def test_ogg_needs_a_package(art, monkeypatch):
    open(f"{art}/song.ogg", "wb").close()
    monkeypatch.setitem(sys.modules, "soundfile", None)
    with pytest.raises(AssetError, match="song.ogg.*soundfile"):
        Assets(art)
    fake = types.SimpleNamespace(read=lambda path, dtype, always_2d: (np.ones((50, 1), np.float32), 44100))
    monkeypatch.setitem(sys.modules, "soundfile", fake)
    assert Assets(art).sounds["song"].data.shape == (50, 2)


# ── shaders ──
SKY = """
from __future__ import annotations
import warp as wp
from kor.shaders import Matter, lit, painted, surface
from kor.wind import WindState

@wp.struct
class Sky:
    low: wp.vec3
    line: float
    wind: WindState

@surface
def dusk(p: wp.vec2, uv: wp.vec2, t: float, q: Sky) -> Matter:
    if uv[1] > q.line:
        return lit(wp.vec3(0.0, %s, 0.0), 0.25)
    return painted(q.low * uv[1] + wp.vec3(0.0, 0.0, q.wind.steady), 1.0)

@surface
def posts(p: wp.vec2, uv: wp.vec2, t: float) -> Matter:
    m = Matter()
    if int(p[0]) == 5:
        m.alpha = 0.5
        m.albedo = wp.vec3(1.0, 1.0, 1.0)
        m.solid = t
    return m

@wp.kernel
def k_fill(a: wp.array(dtype=float)):
    a[wp.tid()] = 1.0
"""


@pytest.fixture
def skies(tmp_path):
    path, stamps = tmp_path / "skies.py", iter(range(1, 99))

    def save(text):
        path.write_text(text)
        os.utime(path, (1e9, 1e9 + next(stamps)))
        return str(path)
    save(SKY % "0.5")
    return save


def test_surface_shaders_write_surfaces(skies):
    from kor.gbuffer import GBuffer
    from kor.shaders import Live, Pass
    from kor.wind import Wind
    live, g, wind = Live(skies(SKY % "0.5"), "cpu"), GBuffer(8, 4, "cpu"), Wind(steady=0.25)
    sky, posts = Pass(live, "dusk", low=(1, 0, 0), line=0.7, wind=wind.state), Pass(live, "posts")
    g.wipe()
    sky.draw(g)
    posts.draw(g, (3.6, 0), 0.5)                              # the camera moves in whole pixels: world 5 is column 2
    a, G = g.g.albedo.numpy(), g.g
    assert a[1, 0].tolist() == pytest.approx([0.375, 0, 0.25]) and a[3, 0].tolist() == pytest.approx([0, 0.5, 0])
    assert a[3, 2].tolist() == pytest.approx([0.5, 0.75, 0.5]) and G.solid.numpy()[3].tolist() == [0, 0, 0.25, 0, 0, 0, 0, 0]
    assert G.lit.numpy()[:, 0].tolist() == [0, 0, 0, 1] and G.far.numpy()[:, 0].tolist() == [1, 1, 1, 0.25]
    sky.set(low=(0, 1, 0))                                    # launch() must notice that the same struct changed
    sky.draw(g)
    assert g.g.albedo.numpy()[1, 0].tolist() == pytest.approx([0, 0.375, 0.25])
    with pytest.raises(TypeError, match="hue"):
        sky.set(hue=1)
    with pytest.raises(TypeError, match="@surface"):
        Pass(live, "k_fill")


def test_shaders_change_while_running_and_errors_keep_the_old_one(skies, capfd):
    from kor.gbuffer import GBuffer
    from kor.shaders import Live, Pass
    before = set(sys.modules)
    live, g = Live(skies(SKY % "0.5"), "cpu"), GBuffer(8, 4, "cpu")
    sky = Pass(live, "dusk", low=(1, 0, 0), line=0.7)

    def drawn():
        sky.draw(g)
        return g.g.albedo.numpy()[[1, 3], 0].ravel().tolist()
    assert drawn() == pytest.approx([0.375, 0, 0, 0, 0.5, 0]) and not live.poll(now=True)
    line = SKY[:SKY.index("%s")].count("\n") + 1
    for bad, says in ((SKY % "q.nothing", f"line {line}, in dusk.*nothing"), (SKY % "(", "SyntaxError"),
                      ("import nowhere", "line 1: .*nowhere")):
        skies(bad)
        assert not live.poll(now=True) and live.error and drawn() == pytest.approx([0.375, 0, 0, 0, 0.5, 0])
        assert re.search("(?s)" + says, live.error)
    assert "skies.py not reloaded" in capfd.readouterr().err
    skies((SKY % "0.75").replace("line: float", "line: float\n    more: float"))
    assert live.poll(now=True) and live.error is None and live.count == 1
    assert drawn() == pytest.approx([0.375, 0, 0, 0, 0.75, 0])   # with the parameters it had
    skies(SKY % "0.75" + "x = 1")
    assert live.poll(now=True) and live.x == 1
    old = weakref.ref(sky.shader.kernel.module)
    drawn()
    gc.collect()
    assert old() is None                                      # nor by the Pass, in the launches it remembers
    assert {m for m in sys.modules if "__live" in m} - before == {live._module.__name__}   # old versions aren't hoarded


def test_a_shader_file_that_lost_what_the_game_uses_is_refused(skies, capfd):
    from kor.gbuffer import GBuffer
    from kor.shaders import Live, Pass
    live, g = Live(skies(SKY % "0.5"), "cpu"), GBuffer(8, 4, "cpu")
    posts, module = Pass(live, "posts"), live._module
    assert live.k_fill                                        # (as launch(self, live.k_fill, …) does)
    for text in ("", "import warp as wp", (SKY % "0.5").replace("@surface\ndef posts", "def posts"),   # as while being saved
                 (SKY % "0.5").replace("@wp.kernel", "")):
        skies(text)
        assert not live.poll(now=True) and live._module is module and (live.error is None) == (text == "")
        posts.draw(g)
    assert "k_fill: used by the game" in live.error and "k_fill" in capfd.readouterr().err
    skies((SKY % "0.5").replace("def dusk", "def dawn"))      # what nobody used may go
    assert live.poll(now=True) and live.error is None


def test_a_pass_follows_the_wind_and_alpha_stays_below_1(skies):
    from kor.gbuffer import GBuffer
    from kor.shaders import Live, Pass
    from kor.wind import Wind
    live, g, wind = Live(skies((SKY % "0.5").replace("m.alpha = 0.5", "m.alpha = 3.0")), "cpu"), GBuffer(8, 4, "cpu"), Wind(0.2)
    sky = Pass(live, "dusk", line=0.7, wind=wind.state)
    wind.steady = 0.9
    wind.update(9.0)
    sky.draw(g)
    assert g.g.albedo.numpy()[0, 0, 2] == pytest.approx(0.9, abs=1e-3)
    Pass(live, "posts").draw(g)
    assert g.g.albedo.numpy()[0, 5].tolist() == [1, 1, 1]


def test_surface_refuses_other_signatures():
    import warp as wp
    from kor.shaders import surface

    def f(p: wp.vec2, t: float):
        ...
    with pytest.raises(TypeError, match="f: the arguments"):
        surface(f)
