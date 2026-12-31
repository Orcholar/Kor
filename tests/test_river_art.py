"""The example's drawn art: what it promises to those who use it. (Whether it is any good, only eyes can tell.)"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import river_art as art  # noqa: E402

from kor.sprites import Sheet  # noqa: E402


@pytest.fixture(scope="module")
def loaded():
    sheet = Sheet()
    return sheet, art.load(sheet), art.everything()


def test_a_sheet_takes_it_all(loaded):
    sheet, clips, sprites = loaded
    sheet.build("cpu")
    assert all(x is not None for x in sheet.surfaces())
    for name, (rgba, origin, extras) in sprites.items():
        assert rgba.dtype == np.uint8 and set(np.unique(rgba[..., 3])) <= {0, 255}, name          # crisp edges
        assert rgba[0, :, 3].any() and rgba[-1, :, 3].any(), name                                  # cropped to what is there
        assert np.hypot(*extras["normal"].T).max() <= 1.0, name
    for clip in clips.values():
        assert all(f in sheet.regions for f in clip.frames)


def test_same_seed_same_art(loaded):
    again = art.undergrowth(1) | art.camp(1) | art.folks(1) | {k: v for k, v in art.trees(1).items() if k.startswith("near")}
    for name, (rgba, _, extras) in again.items():
        assert np.array_equal(rgba, loaded[2][name][0]) and np.array_equal(extras["normal"], loaded[2][name][2]["normal"]), name
    assert art.undergrowth(2)["bush/0"][0].shape != loaded[2]["bush/0"][0].shape or not np.array_equal(
        art.undergrowth(2)["bush/0"][0], loaded[2]["bush/0"][0])


def test_people_are_small_under_the_trees(loaded):
    up = lambda name: loaded[2][name][1][1]                      # height above the feet
    assert all(up(f"near/{i}") > 196 for i in range(6))          # they leave the top of the screen
    assert all(88 <= up(f"{k}/{i}") <= 185 for k in ("spruce", "pine", "birch") for i in range(4))
    assert 22 <= up("wanderer/idle/0") <= 26 and 32 <= up("rider/idle/0") <= 37 and 64 <= up("tower") <= 84


def test_no_foot_slides(loaded):
    """Travelling at PACE, a foot on the ground stays where it is from one frame to the next."""
    _, clips, sprites = loaded
    assert {"wanderer/walk", "raider/walk", "rider/walk", "rider/trot", "stag/walk"} <= set(art.PACE)
    for name in ("wanderer/walk", "raider/walk", "rider/walk", "stag/walk"):
        clip, x, before = clips[name], 0.0, None
        for f, d in zip(clip.frames * 2, clip.durations * 2):
            rgba, (ox, oy), _ = sprites[f]
            assert rgba.shape[0] == oy, f                        # the lowest pixels stand on the ground
            down = np.nonzero(rgba[-1, :, 3])[0] - ox + x
            if before is not None:
                assert np.abs(down[:, None] - before).min() <= 1.0, f
                assert np.abs(down[:, None] - before).min(0).mean() < 7, f
            before, x = down, x + art.PACE[name] * d


def test_only_flames_lamps_and_signs_glow(loaded):
    glowing = {n.split("/")[0] for n, (_, _, e) in loaded[2].items() if "glow" in e}
    assert glowing == {"wanderer", "raider", "campfire", "lantern_pole", "tower", "menhir", "firefly"}


def test_backdrop_joins_and_agrees_with_itself():
    b = art.backdrop(3, 512)
    assert b["woods"].shape == (5, 164, 512) and b["woods"].max() == 3 and b["woods"][:, -1].all()     # no gap at the ground
    for h in b["hills"]:                                         # the seam is no bigger a step than any other
        assert abs(h[0] - h[-1]) <= np.abs(np.diff(h)).max() + 1e-3
    h = 164 - np.argmax(b["woods"] > 0, 1)
    assert np.array_equal(h, b["top"]) and (b["under"] <= b["top"]).all()
    assert (np.diff(b["top"].max(1)) > 0).all() and (np.diff(b["shift"]) > 0).all() and (np.diff(b["far"]) < 0).all()
    assert np.array_equal(b["woods"], art.backdrop(3, 512)["woods"])


def test_ground_pieces_join(loaded):
    p = [loaded[2][f"ground/{i}"] for i in range(4)]
    assert all(q[0].shape[1] == 128 and q[1][0] == 0 for q in p)
    for a, b in zip(p, p[1:] + p[:1]):                           # colours run on across every joint, the last one too
        a, b = a[0][int(a[1][1]) + 9:, -1, :3].astype(int), b[0][int(b[1][1]) + 9:, 0, :3].astype(int)
        assert np.abs(a - b).mean() < 22
