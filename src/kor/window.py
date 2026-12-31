"""The window: OpenGL presentation (CUDA writes straight into a GL buffer), a custom title bar on Windows,
vsync that actually works in a window, and the main loop (`run`)."""

from __future__ import annotations

import ctypes
import math
import sys
import time

import warp as wp


def gl_program(gl, vert, frag):
    """Compile and link a GLSL program with plain GL calls (pyglet's ShaderProgram can't introspect a
    samplerBuffer uniform: KeyError 0x8DC2 in pyglet 2.1.19)."""
    import ctypes
    prog = gl.glCreateProgram()
    for src, kind in ((vert, gl.GL_VERTEX_SHADER), (frag, gl.GL_FRAGMENT_SHADER)):
        sh = gl.glCreateShader(kind)
        buf = ctypes.create_string_buffer(src.encode())
        ptr = ctypes.cast(ctypes.pointer(ctypes.cast(buf, ctypes.c_char_p)), ctypes.POINTER(ctypes.POINTER(gl.GLchar)))
        gl.glShaderSource(sh, 1, ptr, None)
        gl.glCompileShader(sh)
        ok = gl.GLint()
        gl.glGetShaderiv(sh, gl.GL_COMPILE_STATUS, ok)
        if not ok.value:
            log = ctypes.create_string_buffer(4096)
            gl.glGetShaderInfoLog(sh, 4096, None, log)
            raise RuntimeError("shader compile failed: " + log.value.decode(errors="replace"))
        gl.glAttachShader(prog, sh)
        gl.glDeleteShader(sh)
    gl.glLinkProgram(prog)
    ok = gl.GLint()
    gl.glGetProgramiv(prog, gl.GL_LINK_STATUS, ok)
    if not ok.value:
        log = ctypes.create_string_buffer(4096)
        gl.glGetProgramInfoLog(prog, 4096, None, log)
        raise RuntimeError("shader link failed: " + log.value.decode(errors="replace"))
    return prog


class PixelBuffer:
    """The OpenGL buffer a frame is rendered into (uint32 RGBA, bottom row first). On CUDA it is registered with
    CUDA and the kernels write straight into it (zero copy); without CUDA the frame is rendered into host memory
    and uploaded. Re-allocated when the number of pixels changes (window resize in the default present mode)."""

    def __init__(self, gl, dev):
        self.gl, self.dev, self.n, self.reg, self.host = gl, dev, 0, None, None
        self.id = gl.GLuint()
        gl.glGenBuffers(1, self.id)

    def ensure(self, n):
        if n == self.n:
            return
        gl = self.gl
        self.reg = None                                       # unregister (RegisteredGLBuffer.__del__) first
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, self.id)
        gl.glBufferData(gl.GL_PIXEL_UNPACK_BUFFER, n * 4, None, gl.GL_STREAM_DRAW)
        gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)
        if self.dev.is_cuda:
            self.reg = wp.RegisteredGLBuffer(self.id.value, self.dev, flags=wp.RegisteredGLBuffer.WRITE_DISCARD)
        else:
            self.host = wp.zeros(n, dtype=wp.uint32, device=self.dev)
        self.n = n

    def render(self, fn):
        """fn(pix) fills the buffer."""
        if self.reg is not None:
            pix = self.reg.map(dtype=wp.uint32, shape=(self.n,))
            try:
                fn(pix)
            finally:
                self.reg.unmap()                              # (closing the window with it mapped crashes the driver)
        else:
            fn(self.host)
            data = self.host.numpy()
            gl = self.gl
            gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, self.id)
            gl.glBufferSubData(gl.GL_PIXEL_UNPACK_BUFFER, 0, data.nbytes, data.ctypes.data)
            gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)


class Presenter:
    """Puts a rendered pixel buffer letterboxed (canvas aspect) into the window. One triangle covers the viewport
    (made from gl_VertexID: no vertex buffers); this replaced pyglet's `Texture.blit`, which builds and deletes a
    VAO and three buffer objects and calls glFlush on every call.

    mode "area" (default): the buffer is bound as a buffer texture and the fragment shader box-filters each window
    pixel's footprint on it. The window loop renders the view at window size (Renderer.raster(view=...)), so this
    is a 1:1 copy — no 33 MB canvas, no buffer→texture upload, no mipmaps.
    mode "mip": the previous look — the 4K canvas is uploaded to a texture, mipmapped (only the levels the current
    scale samples) and drawn with trilinear filtering."""

    VERT = """#version 330 core
    out vec2 uv;
    void main() {
        vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);  // (-1,-1) (3,-1) (-1,3)
        uv = p * 0.5 + 0.5;
        gl_Position = vec4(p, 0.0, 1.0);
    }"""
    FRAG_MIP = """#version 330 core
    in vec2 uv;
    out vec4 colour;
    uniform sampler2D canvas;
    void main() { colour = texture(canvas, uv); }"""
    FRAG_AREA = """#version 330 core
    out vec4 colour;
    uniform samplerBuffer canvas;   // the pixel buffer, row 0 at the bottom
    uniform ivec2 size;             // its width, height
    uniform vec2 origin;            // viewport origin in the window
    uniform vec2 k;                 // buffer pixels per window pixel
    void main() {
        vec2 a = (gl_FragCoord.xy - origin - 0.5) * k;     // this window pixel's footprint on the buffer: [a, b)
        vec2 b = a + k;
        ivec2 i0 = max(ivec2(floor(a)), ivec2(0));
        ivec2 i1 = min(ivec2(ceil(b)) - 1, size - 1);
        vec4 acc = vec4(0.0);
        float wsum = 0.0;
        for (int y = i0.y; y <= i1.y; ++y) {
            float wy = min(b.y, float(y + 1)) - max(a.y, float(y));
            for (int x = i0.x; x <= i1.x; ++x) {
                float w = wy * (min(b.x, float(x + 1)) - max(a.x, float(x)));
                acc += w * texelFetch(canvas, y * size.x + x);
                wsum += w;
            }
        }
        colour = acc / wsum;
    }"""

    def __init__(self, gl, OW, OH, mode="area"):
        self.gl, self.OW, self.OH, self.mode = gl, OW, OH, mode
        self.prog = gl_program(gl, self.VERT, self.FRAG_AREA if mode == "area" else self.FRAG_MIP)
        self.loc = {n: gl.glGetUniformLocation(self.prog, n.encode()) for n in ("canvas", "size", "origin", "k")}
        self.vao = gl.GLuint()
        gl.glGenVertexArrays(1, self.vao)                    # core profile: a draw needs some VAO bound
        self.tex = gl.GLuint()
        gl.glGenTextures(1, self.tex)
        self.target = gl.GL_TEXTURE_BUFFER if mode == "area" else gl.GL_TEXTURE_2D
        self.state = None                                    # what the uniforms / buffer binding were set for
        self.levels = None
        if mode == "mip":
            gl.glBindTexture(self.target, self.tex)
            gl.glTexImage2D(self.target, 0, gl.GL_RGBA8, OW, OH, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
            gl.glTexParameteri(self.target, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
            gl.glTexParameteri(self.target, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(self.target, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(self.target, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
            gl.glBindTexture(self.target, 0)

    def view(self, fw, fh):
        """The letterboxed viewport (x0, y0, w, h) for a fw×fh framebuffer: the canvas never changes shape."""
        s = min(fw / self.OW, fh / self.OH)
        w, h = max(1, int(self.OW * s)), max(1, int(self.OH * s))
        return (fw - w) // 2, (fh - h) // 2, w, h

    def __call__(self, fw, fh, buf, bw, bh):
        """Draw buffer `buf` (a GL buffer id holding bw×bh pixels) into the letterboxed viewport."""
        gl = self.gl
        x0, y0, w, h = self.view(fw, fh)
        gl.glUseProgram(self.prog)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(self.target, self.tex)
        if self.mode == "area":
            state = (buf, bw, bh, x0, y0, w, h)
            if self.state != state:
                if self.state is None or self.state[:3] != state[:3]:
                    gl.glTexBuffer(self.target, gl.GL_RGBA8, buf)     # (re-)attach: the buffer may be re-allocated
                self.state = state
                gl.glUniform1i(self.loc["canvas"], 0)
                gl.glUniform2i(self.loc["size"], bw, bh)
                gl.glUniform2f(self.loc["origin"], float(x0), float(y0))
                gl.glUniform2f(self.loc["k"], bw / w, bh / h)
        else:
            gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, buf)
            gl.glTexSubImage2D(self.target, 0, 0, 0, bw, bh, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, 0)
            gl.glBindBuffer(gl.GL_PIXEL_UNPACK_BUFFER, 0)
            # trilinear sampling at this scale reads levels floor(lod)..ceil(lod) only: build just those
            levels = max(0, math.ceil(math.log2(max(bw / w, bh / h)) - 1e-4))
            if levels != self.levels:
                self.levels = levels
                gl.glTexParameteri(self.target, gl.GL_TEXTURE_MAX_LEVEL, levels)
            if levels:
                gl.glGenerateMipmap(self.target)
        gl.glViewport(x0, y0, w, h)
        gl.glBindVertexArray(self.vao)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
        gl.glBindVertexArray(0)
        gl.glBindTexture(self.target, 0)
        gl.glUseProgram(0)
        gl.glViewport(0, 0, fw, fh)


class TitleBar:
    """A thin black title bar instead of the Windows caption (Windows only; elsewhere it does nothing).

    The window keeps its normal style (WS_OVERLAPPEDWINDOW), so moving, Aero snap, double-click to maximise, the
    system menu, minimise/maximise animations and the invisible resize borders all stay native. Two window
    subclasses change only what is needed:
    - frame window, WM_NCCALCSIZE: the client area starts at the window's top edge (the caption is gone; sides and
      bottom keep their invisible resize borders). Maximised, the top is inset by the frame so nothing is off-screen.
    - frame window, WM_NCHITTEST: in the bar → HTCAPTION (drag, snap, double-click, right-click menu); top few
      pixels → HTTOP/HTTOPLEFT/HTTOPRIGHT (resize).
    - pyglet's view (child) window, WM_NCHITTEST: HTTRANSPARENT over the bar except the three buttons, so the frame
      window answers. The buttons stay client area: pyglet's mouse events click them.
    The bar itself is drawn with GL into the top `px` rows of the framebuffer; the picture goes below it."""

    H, BW = 24, 40                            # bar height, button width (logical pixels; × DPI scale)
    MIN, MAX, RESTORE, CLOSE = "", "", "", ""   # Segoe Fluent Icons / MDL2 Assets

    def __init__(self, win, gl, title):
        self.win, self.gl = win, gl
        self.on = sys.platform == "win32" and hasattr(win, "_hwnd")
        self.px = 0
        if not self.on:
            return
        import pyglet
        from ctypes import wintypes as wt
        LRESULT = ctypes.c_ssize_t
        self.WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)
        u = self.u = ctypes.WinDLL("user32")
        u.SetWindowLongPtrW.restype = ctypes.c_void_p
        u.SetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_void_p]
        u.CallWindowProcW.restype = LRESULT
        u.CallWindowProcW.argtypes = [ctypes.c_void_p, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        u.GetDpiForWindow.argtypes = [wt.HWND]
        u.GetSystemMetricsForDpi.argtypes = [ctypes.c_int, wt.UINT]
        for f in ("GetWindowRect", "GetClientRect", "ScreenToClient", "IsZoomed", "ShowWindow", "SetWindowPos",
                  "GetWindowLongW", "GetCursorPos"):
            getattr(u, f).argtypes = None
        self.hwnd, self.view = wt.HWND(win._hwnd), wt.HWND(win._view_hwnd)
        self.RECT, self.POINT = wt.RECT, wt.POINT

        dwm = ctypes.WinDLL("dwmapi")
        for attr, val in ((20, 1),            # DWMWA_USE_IMMERSIVE_DARK_MODE
                          (34, 0x00262626),   # DWMWA_BORDER_COLOR (COLORREF 0x00BBGGRR): a hairline, not white
                          (35, 0x00000000)):  # DWMWA_CAPTION_COLOR
            v = ctypes.c_uint(val)
            dwm.DwmSetWindowAttribute(self.hwnd, attr, ctypes.byref(v), 4)

        self.procs = []                       # keep the ctypes callbacks alive
        self.old = {}
        for h, fn in ((self.hwnd, self._frame_proc), (self.view, self._view_proc)):
            cb = self.WNDPROC(fn)
            self.procs.append(cb)
            self.old[h.value] = u.SetWindowLongPtrW(h, -4, ctypes.cast(cb, ctypes.c_void_p))  # GWLP_WNDPROC
        self._metrics()
        self.reframe()

        fonts = ["Segoe Fluent Icons", "Segoe MDL2 Assets"]
        self.batch = pyglet.graphics.Batch()
        s = self.scale
        self.title = pyglet.text.Label(title, font_name="Segoe UI", font_size=12 * s, dpi=72,
                                       color=(150, 150, 150, 255), anchor_y="center", batch=self.batch)
        self.icons = [pyglet.text.Label(g, font_name=fonts, font_size=10 * s, dpi=72, color=(200, 200, 200, 255),
                                        anchor_x="center", anchor_y="center", batch=self.batch)
                      for g in (self.MIN, self.MAX, self.CLOSE)]
        self.size = None
        self.pressed = None

    # -- Win32 ------------------------------------------------------------------------------------------------------
    def _metrics(self):
        u = self.u
        dpi = u.GetDpiForWindow(self.hwnd) or 96
        self.scale = dpi / 96
        self.px = round(self.H * self.scale)
        self.bw = round(self.BW * self.scale)
        self.frame = u.GetSystemMetricsForDpi(33, dpi) + u.GetSystemMetricsForDpi(92, dpi)  # SM_CYFRAME + padding
        self.grip = max(4, round(5 * self.scale))                # top resize band

    def active(self):
        return self.on and not self.win.fullscreen

    def zoomed(self):
        return bool(self.u.IsZoomed(self.hwnd))

    def reframe(self):
        """Make Windows recompute the frame (after installing the subclass or leaving fullscreen)."""
        self.u.SetWindowPos(self.hwnd, None, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020)

    def fit(self, cw, ch):
        """Resize the window so its client area is cw × ch (pyglet sizes it as if it had a caption)."""
        u, w, c = self.u, self.RECT(), self.RECT()
        u.GetWindowRect(self.hwnd, ctypes.byref(w))
        u.GetClientRect(self.hwnd, ctypes.byref(c))
        u.SetWindowPos(self.hwnd, None, 0, 0, w.right - w.left + cw - c.right, w.bottom - w.top + ch - c.bottom,
                       0x0002 | 0x0004 | 0x0010)             # NOMOVE | NOZORDER | NOACTIVATE

    def _cursor(self, hwnd, lparam=None):
        p = self.POINT()
        if lparam is None:
            self.u.GetCursorPos(ctypes.byref(p))
        else:
            p.x, p.y = ctypes.c_int16(lparam & 0xFFFF).value, ctypes.c_int16((lparam >> 16) & 0xFFFF).value
        self.u.ScreenToClient(hwnd, ctypes.byref(p))
        return p.x, p.y

    def button_at(self, x, y):
        """0 minimise, 1 maximise/restore, 2 close, or None; x, y in client pixels from the top-left."""
        c = self.RECT()
        self.u.GetClientRect(self.view, ctypes.byref(c))
        if not (0 <= y < self.px) or (y < self.grip and not self.zoomed()):
            return None
        i = (x - (c.right - 3 * self.bw)) // self.bw
        return i if 0 <= i < 3 else None

    def _frame_proc(self, hwnd, msg, wp, lp):
        old = self.old[hwnd]
        if msg == 0x0083 and wp and self.active():                       # WM_NCCALCSIZE
            rc = self.RECT.from_address(lp)
            top = rc.top
            self.u.CallWindowProcW(old, hwnd, msg, wp, lp)
            rc.top = top + (self.frame if self.zoomed() else 0)
            return 0
        if msg == 0x02E0:                                                # WM_DPICHANGED
            r = self.u.CallWindowProcW(old, hwnd, msg, wp, lp)
            self._metrics()
            self.size = None
            return r
        r = self.u.CallWindowProcW(old, hwnd, msg, wp, lp)
        if msg == 0x0084 and r == 1 and self.active():                   # WM_NCHITTEST → HTCLIENT
            x, y = self._cursor(hwnd, lp)
            if y < self.grip and not self.zoomed():
                c = self.RECT()
                self.u.GetClientRect(hwnd, ctypes.byref(c))
                return 13 if x < self.frame else 14 if x >= c.right - self.frame else 12  # HTTOPLEFT/RIGHT, HTTOP
            if y < self.px and self.button_at(x, y) is None:
                return 2                                                 # HTCAPTION
        return r

    def _view_proc(self, hwnd, msg, wp, lp):
        if msg == 0x0084 and self.active():                              # WM_NCHITTEST
            x, y = self._cursor(hwnd, lp)
            if y < self.px and self.button_at(x, y) is None:
                return -1                                                # HTTRANSPARENT: the frame window answers
        return self.u.CallWindowProcW(self.old[hwnd], hwnd, msg, wp, lp)

    # -- mouse (from pyglet's view window) ---------------------------------------------------------------------------
    def press(self):
        if self.active():
            self.pressed = self.button_at(*self._cursor(self.view))
        return self.pressed is not None

    def release(self):
        """Returns "close" if the close button was clicked."""
        b, self.pressed = self.pressed, None
        if b is None or not self.active() or self.button_at(*self._cursor(self.view)) != b:
            return None
        if b == 0:
            self.u.ShowWindow(self.hwnd, 6)                                # SW_MINIMIZE
        elif b == 1:
            self.u.ShowWindow(self.hwnd, 9 if self.zoomed() else 3)        # SW_RESTORE / SW_MAXIMIZE
        else:
            return "close"
        return None

    # -- drawing ------------------------------------------------------------------------------------------------------
    def height(self):
        return self.px if self.active() else 0

    def draw(self, fw, fh):
        """Draw the bar into the top rows of the fw × fh framebuffer (GL: y up)."""
        if not self.active() or fh <= self.px:
            return
        gl, px, bw = self.gl, self.px, self.bw
        if self.size != (fw, fh):
            self.size = (fw, fh)
            from pyglet.math import Mat4
            self.win.projection = Mat4.orthogonal_projection(0, fw, 0, fh, -255, 255)
            yc = fh - px / 2
            self.title.position = (round(10 * self.scale), yc, 0)
            for i, lab in enumerate(self.icons):
                lab.position = (fw - (3 - i) * bw + bw / 2, yc, 0)
        self.icons[1].text = self.RESTORE if self.zoomed() else self.MAX
        hover = self.pressed if self.pressed is not None else self.button_at(*self._cursor(self.view))
        gl.glEnable(gl.GL_SCISSOR_TEST)
        gl.glScissor(0, fh - px, fw, px)
        gl.glClearColor(0.0, 0.0, 0.0, 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        if hover is not None:
            gl.glScissor(fw - (3 - hover) * bw, fh - px, bw, px)
            if hover == 2:
                gl.glClearColor(0.77, 0.17, 0.11, 1.0)
            else:
                gl.glClearColor(0.16, 0.16, 0.16, 1.0)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        gl.glDisable(gl.GL_SCISSOR_TEST)
        gl.glClearColor(0.0, 0.0, 0.0, 1.0)
        gl.glViewport(0, 0, fw, fh)
        self.batch.draw()


def run(renderer, engine, timeline, *, title="kor", size=(1600, 900), vsync=False, present="area",
        debug_gl=False, seconds=None, screenshot=None, on_key=None, hud=None):
    """Open a window and run until it is closed (or for `seconds`, then save `screenshot` if given).

    renderer   a kor.renderer.Renderer;  engine  a kor.audio.Engine (already started);  timeline  its Timeline
    present    "area": render at the window's size, the exact box filter of the canvas (default);
               "mip": the whole canvas, scaled by mipmaps (the old look)
    on_key(sym, mod, t, keys) handles the app's keys (keys = pyglet.window.key); kor itself handles
               q/Esc quit · r look · space pause · ↑↓ volume · f fullscreen · h status bar
    hud(c, look, fps) → the status-bar text (24-bit ANSI colour escapes allowed)"""
    import pyglet
    # pyglet checks glGetError after every GL call unless told not to: 311 → 80 µs per tex.blit, 69 → 6 µs per
    # Presenter call (measured 2026-11-24). Must be set before pyglet.gl is imported.
    pyglet.options.debug_gl = debug_gl
    from pyglet import gl

    from .music import SR
    from .renderer import LOOKS

    r = renderer
    W0, H0 = size
    config = gl.Config(double_buffer=True, major_version=3, minor_version=3)
    try:
        win = pyglet.window.Window(W0, H0, caption=title, resizable=True, vsync=vsync, config=config)
    except Exception:
        win = pyglet.window.Window(W0, H0, caption=title, resizable=True, vsync=vsync)

    def apply_vsync():
        # pyglet 2.1 on Windows 8+ ignores vsync in a window: it forces the swap interval to 0 "to avoid conflict
        # with DWM" and skips its DwmFlush fallback (window/win32 set_vsync/flip), so --vsync did nothing.
        # Setting the interval on the GL context directly paces SwapBuffers to the display: 360.0 fps on a
        # 360 Hz screen, frame intervals 2.72–2.82 ms p1–p99 (DwmFlush instead: 1.9–3.7 ms). 2026-11-24.
        if vsync:
            win.context.set_vsync(True)

    apply_vsync()
    bar = TitleBar(win, gl, title)
    if bar.on:
        bar.fit(W0, H0 + bar.px)                        # picture stays 16:9 under the bar
    OW, OH = r.OW, r.OH
    # On NVIDIA, CUDA writes straight into this OpenGL buffer: nothing passes through the CPU.
    buf = PixelBuffer(gl, r.dev)
    presenter = Presenter(gl, OW, OH, present)

    state = dict(paused=False, quit=False, fps=0.0)

    @win.event
    def on_key_press(sym, mod):
        k = pyglet.window.key
        t = time.monotonic() - t0
        if sym in (k.Q, k.ESCAPE):
            state["quit"] = True
        elif sym == k.R:
            r.look = LOOKS[(LOOKS.index(r.look) + 1) % len(LOOKS)]
        elif sym == k.SPACE:
            engine.paused = not engine.paused
        elif sym == k.UP:
            engine.volume = min(1.0, engine.volume + 0.05)
        elif sym == k.DOWN:
            engine.volume = max(0.0, engine.volume - 0.05)
        elif sym == k.F:
            win.set_fullscreen(not win.fullscreen)
            apply_vsync()                                # pyglet re-applies its own (windowed: none) on re-create
            if bar.on and not win.fullscreen:
                bar.reframe()
                bar.fit(win._width, win._height)             # pyglet sized it as if it had a caption
        elif sym == k.H:
            r.hud_on = not r.hud_on
        elif on_key is not None:
            on_key(sym, mod, t, k)

    @win.event
    def on_close():
        state["quit"] = True

    @win.event
    def on_mouse_press(x, y, button, mod):
        if button == pyglet.window.mouse.LEFT:
            bar.press()

    @win.event
    def on_mouse_release(x, y, button, mod):
        if button == pyglet.window.mouse.LEFT and bar.release() == "close":
            state["quit"] = True

    t0 = last = time.monotonic()
    fps_t, fps_n = t0, 0
    try:
        while not state["quit"]:
            now = time.monotonic()
            dt, last = min(0.1, now - last), now
            c = r.context(now - t0, dt, engine, timeline)
            if r.hud_on and hud is not None:
                r.set_hud(hud(c, r.look, state["fps"]))
            fw, fh = win.get_framebuffer_size()
            fh = max(1, fh - bar.height())                  # the picture goes under the title bar
            if present == "area":
                bw, bh = presenter.view(fw, fh)[2:]
                buf.ensure(bw * bh)
                buf.render(lambda pix: r.frame(c, pix, view=(bw, bh)))
            else:
                bw, bh = OW, OH
                buf.ensure(OW * OH)
                buf.render(lambda pix: r.frame(c, pix))
            win.dispatch_events()
            win.switch_to()
            win.clear()
            presenter(fw, fh, buf.id.value, bw, bh)
            bar.draw(fw, fh + bar.height())
            win.flip()
            fps_n += 1
            if now - fps_t >= 0.5:
                state["fps"] = fps_n / (now - fps_t)
                fps_t, fps_n = now, 0
            if seconds and now - t0 > seconds:
                if screenshot:
                    pyglet.image.get_buffer_manager().get_color_buffer().save(screenshot)
                break
    finally:
        if seconds:
            print(f"audio underruns: {engine.underruns} · music {engine.played / SR:.1f} s · backend {engine.backend}")
        engine.close()
        win.close()
