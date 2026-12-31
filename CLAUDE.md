# kor — handoff

A GPU engine for living 2-D scenes with generative music, split out of claude fm on 2026-11-25
(https://github.com/Desto2000/claudefm, usually checked out next to this one — now its first app, and its CLAUDE.md has the
long history of how each part was measured).
Repo: https://github.com/Desto2000/Kor (public, branch main). Its game is Emberhold, a side-scrolling
base defence; keep kor free of app specifics.

## Environment and constraints

- **uv only, no global installs.** `uv sync` here makes `.venv`; apps use kor as a path or git dependency
  (claude fm: `kor = { path = "../kor", editable = true }`, so edits here apply there at once).
- Test machine: Windows 11, RTX 3060 Ti. Python 3.14 (`3.14+gil`); requires-python ≥3.10,<3.16. Build backend `uv_build`.
- Working style: be direct, give real numbers, ground claims in official docs
  (Warp: https://nvidia.github.io/warp/), flag unverified assumptions.
- Don't change `kor.music` unless asked. It still holds claude fm's styles (moved whole, by request).

## Layout (`src/kor/`)

- `music/` composer + synthesis (`Composer.next_bar() -> (audio, info)`); `audio.py` `Engine` (renders ahead on a
  thread; sounddevice → mpv/ffplay pipe → silent), `Timeline` (bar info + event times by sample).
- `scene.py` `Scene` (host setup: `ensure(c)` builds X/Y/R grids, then `setup(W, H)`), `GScene` (device side:
  `upload()` → arrays via `arr()`, `draw(c, out)`), base `Ctx` (apps subclass it, adding `__slots__`), `prepare()`.
- `renderer.py` `Renderer(canvas, cell, dev, seed, hud, prefetch, graphs, show=factory)`: scene → sample buffer
  `(rows*4, cols*2)` vec3 → cells → pixels; dissolves (`k_dissolve`), async auto-exposure, status bar (`set_hud`
  parses 24-bit ANSI colour). The show factory `(rng, dev, prefetch)` returns an object with `.scene`, `.prev`,
  `.fade_t`, `.FADE`, `.context(t, dt, W, H, s, timeline, a, sx, sy)`.
- `window.py` `run(renderer, engine, timeline, title, vsync, present, on_key, hud, …)`: pyglet window, working
  vsync (set on the GL context; pyglet 2.1 ignores it windowed), Windows title bar drawn in GL, zero-copy
  CUDA→GL presentation (`PixelBuffer`, `Presenter`); handles q/Esc, r, space, ↑↓, f, h; `on_key(sym, mod, t, keys)`.
- The game layer (pixel look), independent of `renderer.py` and `window.run`:
  - `app.py` `App(title, canvas, window, hz).run(game)` / `.headless(game, ticks, script)`, `Game` (load, update, draw),
    `Clock`. Fixed timestep; draws once per refresh. Reuses `PixelBuffer`, `Presenter`, `TitleBar` from `window.py`.
  - `canvas.py` `Canvas(W, H, dev)`: `color` (vec3) + `mask` (how much light acts). Pass order: own kernels → lit sprites
    → solid particles → `light()` → glow particles / unlit sprites → HUD → `present()`.
  - `sprites.py` `Sheet`, `SpriteBatch`: sprites are binned into 16×16 tiles in submission order, then blended per pixel
    (no write races). At most `PER_TILE` (160) per tile and `capacity` per batch: check `.crowded()`, `.dropped`.
  - `particles.py`, `font.py`, `input.py` (no pyglet import; edges last until a tick has seen them).
  - `pads.py` `Pads`: turns pads into `Input` keys (`pad_…`) and sticks (y down). `App.run` opens and polls it. pyglet
    queues what its reader threads see and only its own event loop hands it out, so `poll()` does that; without it pads
    are silently dead. Its XInput D-pad vector says "centred" on a direct right → left; `_dpad` reads the buttons.
  - `store.py` `Store`, `Settings`; `menu.py` `Menu` and its items (they change an attribute of any object).
  - `sound.py` `Mixer` owns the only output stream (WASAPI on Windows); music decks are `Engine`s that are pulled, never
    `start_output()`ed. `RemoteComposer` keeps synthesis off the game's GIL (needs a `__main__` guard).
- The lit stage (0.4.0; DESIGN.md has the frame, the contracts and the budget): `gbuffer.py` (surfaces, linear light), `wind.py`,
  `light.py` (radiance cascades), `finish.py` (sun, water, mist, bloom, grading, overlay), `actors.py`, `backdrop.py`, `stage.py`; content:
  `assets.py`, `aseprite.py`, `anim.py`, `shaders.py`. `examples/river.py` with `river_art.py` (art drawn by numpy) is its show piece:
  look at it after changing any of these (`Scene(...).stage.image(1920, 1080)`); numbers alone don't show ugliness.
- `launch.py` `launch(owner, kernel, dim, inputs, device)`: cached `wp.Launch` per call site, re-packs only changed
  args (structs by content); `upload()` numpy → device as a launch, so it keeps its place in the frame; `FrameGraph`: a frame's
  launches as one CUDA graph (params updated via `cuGraphExecKernelNodeSetParams`). `App.run` uses it for every game: what Warp does at
  once (copy, assign, numpy) splits the frame if it touches arrays of waiting launches; raw pointers need `staging()` first.
- `cells.py` (`Atlas`, `k_cells_ascii/blocks/braille`), `raster.py` (`raster_kernel(cw, ch, hcw)` → `k_raster`,
  `k_raster_view`), `gpu.py` (Warp funcs, `k_dots`, `k_dissolve`), `fx.py` (fire sim, smoke, embers, reflection,
  fog, weather particles, snow), `glyphs.py` (ramps, ink, 2×4 glyph shapes), `util.py` (rgb, stops, noise).

## Rules that keep it fast and correct

- Every kernel goes through `launch()`. Launch sizes that stay the same are cheapest (pass active counts as params); a changed
  one updates its node of the frame's graph, nothing is captured anew.
- No Warp calls on worker threads (Warp's docs don't cover multi-threaded host use): `prepare()` runs setup and
  `GScene.pack()` (arrays stay host-side `Packed`), `commit()` copies on the main thread. Apps that prefetch should
  `sys.setswitchinterval(0.0005)` (at 5 ms, GIL handoffs cost the render loop 13–21 ms).
- Exposure readback stays after the frame's kernels (async, used 15 frames later).
- Kernels in one module can call `@wp.func`s from another (verified: `fx`, `cells`, `raster` and claude fm's
  kernels use `kor.gpu`'s funcs).

- The game layer's passes must give the same pixels for the same input (tests compare exact pixels).

## Verifying changes

`uv run pytest` covers the game layer on Warp's CPU device, without a window (run the files in parallel: ~15 s; the first run
compiles kernels). `uv run python tools/bench.py [--load tools/bench_river.py]` measures frame times against the budget; only on
a quiet machine, a busy CPU doubles the Python figures.

For the show side:

Frame hashes can't prove a refactor output-identical: particle/snow/ember kernels race (a few rows differ run to
run). Use claude fm's `tools/launch_trace.py record before/ … compare before/ after/`: every launch's kernel,
size, params and input-array hashes, host scene state and 12 music bars. Expected noise: ~15 auto-exposure values
(|Δ| ≤ 2e-5) and a few frame rows in Mountains, Lake, Summit, SnowCamp.

## Status (2026-11-25)

- Split verified against claude fm's pre-split code: 9,228 launches, host state and music identical (only the
  noise above). Window 4K → 1600×900: ~1275 fps uncapped, 0 audio underruns. Tools (preview, story) work.
- Per-kernel GPU time identical to before the split (best of 3: +0.2% / +0.7% total). claude fm's wall-clock
  `--bench` read 5–8% slower in best-of-3 A/B runs in both orders (~0.05 ms/frame, mostly the raster stage's wall
  time while its kernel time is unchanged); not explained — host-side or measurement, worth one profile.
- 2026-12-31, 0.2.0: the game layer above. First game: Emberhold (side-scrolling base defence). RTX 3060 Ti, 480×270 canvas
  in a 1440×810 window with music and war decks: 353 fps on a 360 Hz screen, frame p50 2.8 / p99 5.1 ms, 0 underruns.
- 2026-12-31, 0.3.0: pads, rebinding, menus, saved files, volume glides. Checked in a real window through pyglet's XInput
  device with made-up pad states; **no physical pad has been tried**, nor DirectInput pads or rumble. Looking for pads
  costs ~0.8 s at the start (`App.run(pads=False)` skips it).
- 2026-12-31, 0.4.0: the lit stage, assets, animation, shaders; frames of games as one CUDA graph. 1920×1080, medians: the stress scene
  (10,000 actors, 100 lamps, light, water, bloom) 1.0 ms GPU + 0.27 ms Python, the river scene 1.3 + 0.55; the river in a real window
  360 fps, frame p99 3.3 ms. Emberhold's p99 with music: no gain on a quiet machine (~3.4 ms either way), far fewer slow frames
  when the CPU is busy. **Not tried**: saving from Aseprite itself (the reader was checked against files it wrote), other cards.
- 2027-01-01, 0.5.0: `ActorBatch` and `defaults.json`, made for moving Emberhold's drawing onto `Stage` (one layer of Python-told actors
  before the flames, one behind). Its loop without a window: ~700 fps at 1920×1080, p99 1.8 ms.
- `App.pointer(on)` shows or hides the mouse pointer. A stick makes the pad `Input.device` as soon as it moves beyond its dead
  zone; held still it doesn't take it back from the mouse (`MOVED` in `pads.py`), or prompts would flicker.
- Whole art pixels: the camera moves by them (4 screen pixels at 1080p), as in most pixel-art games. Smooth sub-pixel scrolling
  would need every parallax layer to be composed at window size.
- Open: `Renderer` still knows the status bar and `LOOKS` (ascii/blocks/braille). (The pixel look for
  games is separate: `canvas.py`.)
