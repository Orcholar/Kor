# kor — handoff

A GPU engine for living 2-D scenes with generative music, split out of claude fm on 2026-11-25
(https://github.com/Desto2000/claudefm, usually checked out next to this one — now its first app, and its CLAUDE.md has the
long history of how each part was measured).
Repo: https://github.com/Desto2000/Kor (public, branch main). The next intended app is a side-scrolling
base-defence game; keep kor free of app specifics.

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
- `launch.py` `launch(owner, kernel, dim, inputs, device)`: cached `wp.Launch` per call site, re-packs only changed
  args; `FrameGraph`: a frame's launches as one CUDA graph (params updated via `cuGraphExecKernelNodeSetParams`).
- `cells.py` (`Atlas`, `k_cells_ascii/blocks/braille`), `raster.py` (`raster_kernel(cw, ch, hcw)` → `k_raster`,
  `k_raster_view`), `gpu.py` (Warp funcs, `k_dots`, `k_dissolve`), `fx.py` (fire sim, smoke, embers, reflection,
  fog, weather particles, snow), `glyphs.py` (ramps, ink, 2×4 glyph shapes), `util.py` (rgb, stops, noise).

## Rules that keep it fast and correct

- Every kernel goes through `launch()`. Keep launch sizes fixed per scene (pass active counts as params) or the
  frame's CUDA graph is re-captured.
- No Warp calls on worker threads (Warp's docs don't cover multi-threaded host use): `prepare()` runs setup and
  `GScene.pack()` (arrays stay host-side `Packed`), `commit()` copies on the main thread. Apps that prefetch should
  `sys.setswitchinterval(0.0005)` (at 5 ms, GIL handoffs cost the render loop 13–21 ms).
- Exposure readback stays after the frame's kernels (async, used 15 frames later).
- Kernels in one module can call `@wp.func`s from another (verified: `fx`, `cells`, `raster` and claude fm's
  kernels use `kor.gpu`'s funcs).

## Verifying changes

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
- Open: `Renderer` still knows the status bar and `LOOKS` (ascii/blocks/braille); a pixel look (sample buffer →
  window directly) was discussed for the game and isn't built.
