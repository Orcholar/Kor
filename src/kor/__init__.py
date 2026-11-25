"""kor — a GPU engine for living 2-D scenes with generative music.

    kor.music      the composer and synthesis engine (instruments, styles, mixing)
    kor.audio      audio output (Engine) and the timeline the visuals follow
    kor.scene      Scene (host setup), GScene (device drawing), Ctx, background preparation
    kor.renderer   the frame: scene → sample buffer → cells → pixels
    kor.window     OpenGL presentation, title bar, vsync, the main loop
    kor.launch     cheap kernel launches and per-frame CUDA graphs
    kor.gpu, kor.fx, kor.cells, kor.raster, kor.glyphs, kor.util   kernels and tables

Importing `kor` itself loads nothing heavy; import the submodules you use."""

__version__ = "0.1.0"
