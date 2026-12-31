"""kor — a GPU engine for 2-D games and living scenes, with generative music.

    kor.music      the composer and synthesis engine (instruments, styles, mixing)
    kor.audio      audio output (Engine) and the timeline the visuals follow
    kor.scene      Scene (host setup), GScene (device drawing), Ctx, background preparation
    kor.renderer   the frame: scene → sample buffer → cells → pixels
    kor.window     OpenGL presentation, title bar, vsync, the main loop
    kor.launch     cheap kernel launches and per-frame CUDA graphs

  for games (the pixel look):
    kor.app        App, Game: window, fixed-timestep loop, headless runs
    kor.canvas     the low-resolution canvas, lights, scaling to the window
    kor.sprites    Sheet (atlas) and SpriteBatch;  kor.font  text;  kor.particles  Particles
    kor.input      actions bound to keys, mouse buttons and pads; rebinding;  kor.pads  gamepads, rumble
    kor.menu       menus by keyboard, mouse or pad: sliders, toggles, choices, key bindings
    kor.store      saved games and settings
    kor.sound      Mixer: sound effects over crossfading music; RemoteComposer (music in its own process)

    kor.gpu, kor.fx, kor.cells, kor.raster, kor.glyphs, kor.util   kernels and tables

Importing `kor` itself loads nothing heavy; import the submodules you use."""

__version__ = "0.3.0"
