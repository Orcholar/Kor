# The stage: kor's lit pixel look

Goal: drawn pixel art in soft, real light (the mood of the Kingdom games: a river mirroring the scene, forest layers fading
into mist, firelight), computed live, on NVIDIA only. **We draw the shape; kor computes the life**: no light, shadow, wind,
water or weather is ever baked into a sprite.

Budget on an RTX 3060 Ti, 480×270 canvas shown at 1920×1080, 360 Hz: Python ≤ 0.5 ms, GPU ≤ 1.8 ms, 99 % of frames < 2.8 ms.
Stress target: 10,000 animated sprites, 100 lights, bloom, water.

## A frame

    sky (or GBuffer.wipe) → land → Actors (sprites) → fires → particles  canvas size, write surfaces (kor.gbuffer)
    LightField.solve(emit + unseen lamps, solid) → fluence, lx, ly       kor.light: light that bounces and casts shadows
    Finish.render(pix, w, h)                                             kor.finish: window size: surface × smooth light,
                                                                         mist, water, bloom, grading, then the overlay (HUD)

Pixels stay crisp (surfaces are read nearest), light is smooth (read bilinearly at the window's size).

## Contracts between modules (do not change without need; say so if you must)

- `kor.gbuffer`: `GBuffer(W, H, dev)`, `.g` (the `Surface` struct for kernels), `put_surface()` is the only way to write.
  Linear light everywhere; `to_linear` at load time; the last step encodes sRGB.
- `kor.wind`: `Wind`, `WindState`, `wind_at(state, x)`.
- `kor.light`: `LightField(W, H, dev)`; `.lamp(x, y, radius, (r, g, b))` adds a light whose source isn't seen (canvas pixels,
  this frame only); `.solve(gbuffer, sky=(r, g, b))`; results as canvas-size arrays `.fluence`, `.lx`, `.ly` (vec3):
  fluence = mean radiance arriving from all directions in the plane (all around radiance 1 → 1); lx, ly = mean of
  radiance × the unit vector towards where it comes from (x right, y down). `sky` arrives from the upper half plane.
  Kernel helper `sample_bilinear(a, u, v)` (u, v in canvas pixels, centres at +0.5). `lamps(rows)` adds many at once; `reach` (how far
  light carries in air), `bounce` (as a matt wall, per face, one frame later), `soak` (light fading into solids, for the eye only),
  `margin`, `reset()` after a cut. Good values for `solid`: walls and ground 1, trunks 0.1, leaves 0.04, flames 0.
- `kor.finish`: `Look` (dataclass: exposure, saturation, contrast, shadow/highlight tints, vignette, bloom, mist colour and
  density, ambient), `Water` (dataclass: y of the waterline in canvas pixels, colour, clarity, ripple; None: no water),
  `Finish(gbuffer, light, dev)`, `.render(pix, w, h, look, water, overlay, wind, t, camera)`. pix: uint32 RGBA, bottom row first, as
  Canvas.present. `Overlay(W, H, dev)`: a premultiplied RGBA picture drawn on top unlit, only redrawn when it changes.
  `Look.sun` and `sun_from`: a sun that throws shadows and shafts through what is `solid`. Surfaces with far < 0 stand in front of the
  water (reeds, posts; give them hard edges). `Finish.fade`; `Water.reach`, `.glint`. Overlay colours are display values, not linear.
  A flat scene with lit = 0, no mist, no bloom and a neutral Look must come out as it was drawn (±1/255).
- `kor.sprites`: `Sheet.add(name, rgba, origin, normal=None, glow=None, gloss=0.0, solid=None, glow_strength=1.0)` keeps working as before without the new
  arguments. `kor.actors`: `Actors(sheet, capacity)`: sprites that live on the GPU and write surfaces: position, velocity
  free; clip + start time (the GPU picks the frame), flip, scale, angle, tint, alpha, flash, sway (how far the wind bends the top), `far`.
  `ActorBatch(sheet, capacity)`: `begin()`, `draw(clip, x, y, …)`, `rect(…)`: the same looks, immediate, in the order given; sent as one
  small block (~25 µs a batch + 2 µs an actor), so it starts at 64 and grows by itself. An empty one launches nothing.
- `kor.anim`: `Clip` (frames with their own durations, loop or once, events at frames), usable by Actors as device tables and by the
  host (`Animator` with states). `kor.assets`: `Assets(folder)` loads .aseprite/.ase, .png, .wav/.ogg by name into a Sheet, clips, sounds;
  reloads what changed on disk while the game runs. Values in a `name.json` or a folder's `defaults.json` are checked strictly; a sheet made by Assets is held
  weakly, so keep your own reference. Call `poll()` between frames.
- `kor.backdrop`: `Sky`, `Land`/`Ridge`, `Fires`, `Rain`. `kor.shaders`: `@surface`, `Pass`, `Live`.
- `kor.stage`: `Stage(W, H, dev)` ties it together and can be given to App as its canvas (W, H, dev, present, image).

The older `Canvas`/`SpriteBatch` look stays as it is: tests depend on exact pixels.

## Rules

- Every kernel goes through `kor.launch.launch()` with a FIXED launch size per call site (pass counts as params), so a frame can be one
  CUDA graph (FrameGraph defers launches to the end of the frame: a host→device staging buffer may be written once a frame only,
  and nothing may read back in the middle of a frame).
- Same input → same pixels: no write races (order-independent atomics or one thread per pixel).
- No game specifics. Must also run on Warp's CPU device: tests use `dev="cpu"`, need no window, GPU or sound card.
- Python per frame is the scarce thing: numpy blocks and dirty flags, not a loop over objects.
- Comments state why, short, like the rest of the code; lines up to 130 columns.
