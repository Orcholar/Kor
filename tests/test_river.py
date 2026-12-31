"""The river scene of the examples plays through a day without a window, on the CPU device."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from kor.stage import Stage  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    import river
    return river.Scene(Stage(river.W, river.H, "cpu"), hour=17.5)


def test_a_day_and_a_storm_pass(scene):
    for i in range(24 * 40):                                  # a day in 16 s, at 60 ticks a second, riding to and fro
        scene.hour, scene.storm_to = i / 40, float(300 < i < 700)
        if i in (200, 230, 500):
            scene.mount()
        scene.update(1 / 60, 1.0 if i < 480 else -1.0)
        assert scene.sky.horizon > 0 and 40 <= scene.x <= 1460 and 0 <= scene.camera[0] <= 1500 - 480
    assert np.isfinite(scene.leaves.pos).all() and len(scene.near) > 300 and not scene.near.dropped


def test_noon_is_bright_and_midnight_dark_with_the_fire_in_it(scene):
    import river
    scene.camera, scene.x, scene.storm, scene.storm_to = (river.FIRE_X - 240.0, 0.0), river.FIRE_X - 60.0, 0.0, 0.0
    shots = []
    for hour in (12, 0):
        scene.hour, scene.pace = hour, 0.0
        scene.stage.cut()
        scene.update(1 / 60)
        for _ in range(3):
            scene.draw()
            a = np.asarray(scene.stage.image()).astype(int)
        shots.append(a)
    noon, night = shots
    assert noon.mean() > 60 > 45 > night.mean()
    fire = night[170:188, 232:248]
    assert fire[..., 0].max() > 230 and fire[..., 0].mean() > fire[..., 2].mean() + 60
    water = night[216:222, 230:250]                                            # its mirror image
    assert water[..., 0].mean() > night[216:222, 20:60, 0].mean() + 30
