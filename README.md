# kor

A GPU engine for 2-D games and living scenes, with generative music. Scenes are drawn every frame by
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

## Games: the pixel look

For games the same kernels draw into a small canvas (480×270, say) that is scaled to the window with even pixels.
Each frame runs your own kernels, then sprite batches, particles, lights and an unlit HUD batch.

```python
from kor.app import App, Game

class MyGame(Game):
    def load(self, app): ...            # build a Sheet, bind keys: app.input.bind("jump", "space")
    def update(self, dt): ...           # one tick of 1/60 s, whatever the display's refresh rate
    def draw(self, canvas, alpha): ...  # alpha: how far between the last two ticks

App("my game").run(MyGame())
```

| module | what it holds |
| --- | --- |
| `kor.app` | `App` (window, loop, F11), `Game`; `App.headless()` runs ticks without a window, for tests |
| `kor.canvas` | `Canvas`: colour + light mask, `light()`, `present()`, `image()` |
| `kor.sprites` | `Sheet` (packs an atlas), `SpriteBatch` (ordered, alpha, tint, flash, flip, rotate, scale) |
| `kor.particles`, `kor.font` | `Particles` (solid or glowing), a 5×7 font and `text()` |
| `kor.input` | `Input`: actions with `down`, `pressed`, `released`, `axis`, `stick`; `rebind`, `label` for prompts |
| `kor.pads` | gamepads, plugged in at any time: buttons are keys (`pad_a`, `pad_l_left` …); `app.pads.rumble()` |
| `kor.menu` | `Menu` of `Action`, `Slider`, `Toggle`, `Choice`, `KeyBind`, by keyboard, mouse or pad; submenus |
| `kor.store` | `Store` (JSON per user; a crash while saving keeps the version before), `Settings` with defaults |
| `kor.sound` | `Mixer`: effects over crossfading music decks; `RemoteComposer`: music from another process |

Settings, menus and pads fit together:

```python
inp.bind("jump", "space", "pad_a")
settings = Settings(Store("my game"), music=0.6, keys={})
inp.apply(settings.keys)                                  # the player's own keys over the defaults
menu = Menu("Paused", [Action("Resume", lambda: False),   # False leaves the menu
                       Slider("Music", settings, "music", lambda v: setattr(app.mixer, "music", v)),
                       KeyBind("Jump", inp, "jump")])
# each tick while paused:  if not menu.update(inp, dt): settings.keys = inp.custom(); settings.save()
# each frame:              menu.draw(hud, canvas.W / 2, 40)
```

Bars, scores and other text that rarely changes belong in a `kor.font.TextLayer` instead of a `SpriteBatch`: used the same
way, it costs almost nothing while it stays the same. `examples/hello_pixels.py` is a complete small game with all of it: `uv run python examples/hello_pixels.py`.
Tests need no GPU, window or sound card: `uv run pytest`.

## Games: the lit stage

![The river scene at dusk](docs/river.png)

Drawn pixel art in computed light. Sprites are drawn flat, without light or shadow; kor works out the rest for every
frame: light that bounces and is blocked, a sun with shadows and shafts, mist, a river that mirrors the scene, wind, fire,
smoke, rain, bloom and grading. Pixels stay crisp, light is smooth. A `Stage` takes the place of the `Canvas`:

```python
from kor.actors import Actors
from kor.app import App, Game
from kor.assets import Assets
from kor.backdrop import Fires, Land, Ridge, Sky
from kor.finish import NIGHT, Water
from kor.stage import Stage

class MyGame(Game):
    def load(self, app):
        self.t = 0.0
        self.art = Assets("art")                         # .aseprite, .png, .wav; poll() reloads what you save while it runs
        self.people = Actors(self.art.sheet(app.canvas.dev), 1000, clips=self.art.clips)
        self.hero = self.people.add("hero/run", 100, 180)      # file "hero", tag "run": the GPU picks the frame
        self.ground, self.fires = Land([Ridge([0.0], 180, (0.05, 0.04, 0.03), solid=1.0)]), Fires()
        self.fires.add(240, 180)
        app.canvas.look, app.canvas.water = NIGHT, Water(y=200)

    def update(self, dt):
        self.t += dt
        self.art.poll()
        self.app.canvas.wind.update(dt)

    def draw(self, stage, alpha):
        stage.begin(camera=(0, 0), t=self.t)
        stage.sky(Sky(light=(0.03, 0.05, 0.08)))         # from the back to the front
        stage.land(self.ground)
        stage.actors(self.people)
        stage.fires(self.fires)

App("my game", canvas=Stage(480, 270)).run(MyGame())
```

| module | what it holds |
| --- | --- |
| `kor.stage` | `Stage`: the frame, in order; parallax layers, `lamp()`, `rain()`, `overlay` for the HUD |
| `kor.actors` | `Actors`: up to 100,000 animated sprites that live on the GPU; what doesn't change costs nothing. `ActorBatch`: a few hundred told anew every frame, for what a game's own state moves |
| `kor.backdrop` | `Sky`, `Land` (ridges), `Fires` (flame, smoke, light), `Rain` |
| `kor.light` | `LightField`: 2-D global illumination by radiance cascades, up to hundreds of lamps |
| `kor.finish` | `Look` (moods to mix: `DAY`, `DUSK`, `NIGHT`, `STORM`), `Water`, `Overlay` |
| `kor.assets`, `kor.aseprite` | files by name, reloaded while the game runs; layers called normal, glow, gloss and solid are materials; a folder's `defaults.json` speaks for all its pictures |
| `kor.anim` | `Clip`, state `Machine`s with an `Animator` (or an `AnimatorBlock` for thousands), `Spring`, `Tween` |
| `kor.shaders` | `@surface`: a Python function as a shader over the canvas; `Live` reloads it when the file is saved |
| `kor.gbuffer`, `kor.wind` | the surfaces all of them write; the one wind they all ask |

`uv run python examples/river.py` is the scene above, to ride through. It takes 1.3 ms of GPU and 0.55 ms of Python time a
frame at 1920×1080 on an RTX 3060 Ti, and holds 360 fps there; `tools/bench.py` measures scenes against such a budget.
[DESIGN.md](DESIGN.md) explains how the parts fit together.

## Using it: shows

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
