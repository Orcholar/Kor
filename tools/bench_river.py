"""The river scene for the benchmark: `uv run python tools/bench.py --load tools/bench_river.py`. A whole scene, some 75 launches
and seven layers of actors, with a game tick in every sixth frame: hence a little more room than a single technique gets."""

import sys
from pathlib import Path

from bench import scene

from kor.stage import Stage

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import river  # noqa: E402


def register(name, hour, storm=0.0):
    @scene(name, python=0.6, frame=3.0)
    def factory(dev):
        s = river.Scene(Stage(river.W, river.H, dev), pace=0, hour=hour)
        s.storm = s.storm_to = storm

        def draw(i):
            if i % 6 == 0:
                s.update(1 / 60, 1.0 if i // 3000 % 2 == 0 else -1.0)
            s.draw((i % 6 + 1) / 6)
        return s.stage, draw


register("river dusk", 18.8)
register("river night", 23)
register("river storm", 13, 1.0)
