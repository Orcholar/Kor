# kor

A GPU engine for living 2-D scenes with generative music. Scenes are drawn every frame by
[NVIDIA Warp](https://nvidia.github.io/warp/) kernels into a sample buffer, turned into character cells
(ascii, blocks or braille), rasterised with a glyph atlas and written by CUDA straight into an OpenGL buffer.
A music engine composes and synthesises in real time, and the visuals follow it (beats, notes, chord changes).

kor came out of [claude fm](https://github.com/Desto2000/claudefm), a generative lo-fi radio with animated
landscapes, which is now its first app.

## The frame

```
scene (host setup once, kernels every frame)
  → sample buffer  2×4 samples per character cell, vec3 colour
  → cells          one thread per cell: glyph + fg + bg          (kor.cells)
  → pixels         the exact box filter of the canvas, computed
                   straight at the window's size                (kor.raster)
  → OpenGL         zero-copy CUDA → GL buffer                    (kor.window)
```

Every launch goes through `kor.launch.launch`, which records a `wp.Launch` per call site and re-packs only
the arguments that changed; in the window a frame's launches are submitted as one CUDA graph
(`FrameGraph`). Measured with claude fm on an RTX 3060 Ti: 0.5–0.9 ms per frame at a 4K canvas.

## Modules

| module | what it holds |
| --- | --- |
| `kor.music` | the composer and synthesis engine: instruments, styles, mixing (`Composer.next_bar()`) |
| `kor.audio` | `Engine` (renders ahead on a thread; plays via sounddevice, mpv or ffplay, or silent), `Timeline` |
| `kor.scene` | `Scene` (host setup, numpy), `GScene` (device arrays + `draw`), `Ctx`, `prepare()` for worker threads |
| `kor.renderer` | `Renderer`: scene → cells → pixels, dissolves, auto-exposure, status bar |
| `kor.window` | `run()`: window, vsync, title bar (Windows), presentation, keys, main loop |
| `kor.launch` | `launch()`, `FrameGraph` |
| `kor.gpu`, `kor.fx` | Warp helpers; effects: fire simulation, smoke, embers, reflection, fog, weather particles |
| `kor.cells`, `kor.raster`, `kor.glyphs`, `kor.util` | the cell and raster stages, glyph tables, colour and noise helpers |

## Using it

An app provides a *show*: the object that owns the scenes. The renderer asks it for each frame's context and
draws `show.scene` (and `show.prev` during a dissolve).

```python
import time

import numpy as np
import warp as wp

from kor.audio import Engine, Timeline
from kor.music import Composer
from kor.renderer import Renderer
from kor.window import run

wp.init()
r = Renderer(show=MyShow)     # MyShow(rng, dev, prefetch) with .scene, .prev, .fade_t, .FADE, .context(...)
timeline = Timeline()
engine = Engine(Composer(np.random.default_rng()), timeline, 70)
while not engine.ready():
    time.sleep(0.02)
engine.start_output()
run(r, engine, timeline, title="my app")
```

claude fm's `claudefm/show.py` and `claudefm/gpu_scenes.py` are a complete show with scenes.

## Requirements

Python 3.10–3.15 and an NVIDIA GPU with a CUDA driver for real speed (without CUDA, Warp runs on the CPU and
the window falls back to host memory). Dependencies: numpy, warp-lang, pyglet, pillow, sounddevice.
From another uv project:

```toml
[project]
dependencies = ["kor"]

[tool.uv.sources]
kor = { git = "https://github.com/Desto2000/Kor" }
```
