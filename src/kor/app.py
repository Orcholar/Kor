"""The game loop: a window, input, and a fixed-timestep simulation drawn as often as the display refreshes.

    class MyGame(Game):
        def load(self, app): ...            # build sheets, bind keys
        def update(self, dt): ...           # one tick, always the same dt
        def draw(self, canvas, alpha): ...  # alpha: how far between the last two ticks (0..1)

    App("my game", canvas=(480, 270)).run(MyGame())

On an NVIDIA card a frame's kernels go out together as one CUDA graph when draw() is done (kor.launch.FrameGraph): draw with
launch() and upload(); what Warp does by itself (assign, copy, numpy …) still works, but splits the frame when it has to.

App.headless(game, ticks) runs the same loop without a window, clock or sound, for tests and screenshots.
kor.window.run() remains the loop for shows (scenes that follow the music, in the character looks)."""

from __future__ import annotations

import gc
import sys
import time
import warnings

import warp as wp

from .canvas import Canvas
from .input import Input
from .launch import FrameGraph
from .pads import Pads
from .sound import Mixer


class Game:
    """What an app implements."""
    app: "App"

    def load(self, app):
        pass

    def update(self, dt):
        pass

    def draw(self, canvas, alpha):
        pass

    def close(self):
        pass


class Clock:
    """Turns uneven frame times into whole ticks. After a long stall it drops time instead of racing to catch up."""

    def __init__(self, hz=60, max_ticks=5):
        self.dt, self.max_ticks, self.acc = 1 / hz, max_ticks, 0.0

    def advance(self, elapsed):
        self.acc += max(0.0, elapsed)
        n = int(self.acc / self.dt + 1e-9)
        if n > self.max_ticks:
            self.acc = 0.0
            return self.max_ticks
        self.acc = max(0.0, self.acc - n * self.dt)
        return n

    @property
    def alpha(self):
        return min(1.0, self.acc / self.dt)


def key_name(symbol_string):
    """pyglet's symbol name → ours: 'A' → 'a', '_1' → '1', 'RETURN' → 'enter'."""
    s = symbol_string.lower().lstrip("_")
    return {"return": "enter", "num_enter": "enter", "lshift": "shift", "rshift": "shift", "lctrl": "ctrl",
            "rctrl": "ctrl"}.get(s, s)


class App:
    def __init__(self, title="kor", canvas=(480, 270), window=(1440, 810), hz=60, dev=None, mixer=None, graphs=True):
        """canvas: its size, or anything with W, H, dev, present(pix, w, h) and image(), which draw() is then given.
        graphs=False: every kernel is launched by itself (slower; to rule the graph out when something looks wrong)."""
        wp.config.quiet = True
        wp.init()
        self.title, self.window = title, window
        self.canvas = Canvas(*canvas, dev=dev) if isinstance(canvas, (tuple, list)) else canvas
        self.graph = FrameGraph(self.canvas.dev, graphs)
        self.input = Input()
        self.pads = Pads(self.input)
        self.mixer = mixer or Mixer()
        self.clock = Clock(hz)
        self.fps = 0.0
        self.quitting = False
        self.want_fullscreen = None                           # set by fullscreen(), applied between frames
        self.want_pointer = True                              # set by pointer(), likewise
        self.ticks = 0

    def quit(self):
        self.quitting = True

    def fullscreen(self, on=None):
        """Switch fullscreen on, off, or (None) over."""
        self.want_fullscreen = "toggle" if on is None else bool(on)

    def pointer(self, on=True):
        """Show or hide the mouse pointer over the window; before run() or at any time."""
        self.want_pointer = bool(on)

    def _tick(self, game):
        game.update(self.clock.dt)
        self.input.end_tick()
        self.ticks += 1

    def picture(self, game, alpha, pix, w, h):
        """Draw a frame and scale it to w×h into `pix`, in one submission. `pix` must stay mapped until this returns."""
        with self.graph:
            game.draw(self.canvas, alpha)
            self.canvas.present(pix, w, h)

    def headless(self, game, ticks, script=None, draw=True):
        """load() once, then `ticks` ticks; script(app, tick) feeds input before each. Draws the last state."""
        if getattr(game, "app", None) is not self:
            game.app = self
            game.load(self)
        for i in range(ticks):
            if script is not None:
                script(self, i)
            self._tick(game)
            if self.quitting:
                break
        if draw:
            game.draw(self.canvas, 1.0)
        return self.canvas

    def run(self, game, silent=False, seconds=None, pads=True):
        """Open the window and play until quit() (or for `seconds`). Returns frame-time statistics in ms.
        pads=False: no gamepads (looking for them takes most of a second at the start)."""
        import pyglet
        pyglet.options.debug_gl = False                       # before pyglet.gl: a glGetError per call costs a lot
        from pyglet import gl
        from .window import PixelBuffer, Presenter, TitleBar

        sys.setswitchinterval(0.0005)                         # see CLAUDE.md: worker threads vs frame times
        win = pyglet.window.Window(*self.window, caption=self.title, resizable=True, vsync=True,
                                   config=gl.Config(double_buffer=True, major_version=3, minor_version=3))
        win.context.set_vsync(True)                           # pyglet leaves it off for windows on Windows 8+
        cv, inp = self.canvas, self.input
        bar = TitleBar(win, gl, self.title)
        if bar.on:
            bar.fit(self.window[0], self.window[1] + bar.px)
        buf, presenter = PixelBuffer(gl, cv.dev), Presenter(gl, cv.W, cv.H)
        key, buttons = pyglet.window.key, {pyglet.window.mouse.LEFT: "mouse_left",
                                           pyglet.window.mouse.RIGHT: "mouse_right",
                                           pyglet.window.mouse.MIDDLE: "mouse_middle"}
        handled = pyglet.event.EVENT_HANDLED                  # pyglet's own on_key_press closes the window on Esc

        def area():
            fw, fh = win.get_framebuffer_size()
            return fw, max(1, fh - bar.height())

        def move(x, y):
            r = win.get_pixel_ratio()
            x0, y0, w, h = presenter.view(*area())
            inp.mouse = ((x * r - x0) * cv.W / w, cv.H - (y * r - y0) * cv.H / h)
            inp.device = "keys"

        def on_key_press(sym, mod):
            if sym == key.F11 or (sym in (key.RETURN, key.ENTER) and mod & key.MOD_ALT):
                self.fullscreen()
            else:
                inp.key_down(key_name(key.symbol_string(sym)))
            return handled

        def on_key_release(sym, mod):
            inp.key_up(key_name(key.symbol_string(sym)))
            return handled

        def on_mouse_press(x, y, button, mod):
            move(x, y)
            if not (button == pyglet.window.mouse.LEFT and bar.press()) and button in buttons:
                inp.key_down(buttons[button])

        def on_mouse_release(x, y, button, mod):
            move(x, y)
            if button == pyglet.window.mouse.LEFT and bar.release() == "close":
                self.quit()
            if button in buttons:
                inp.key_up(buttons[button])

        def on_mouse_scroll(x, y, sx, sy):
            inp.wheel += sy

        def on_close():
            self.quit()
            return handled

        def focus(on):
            self.pads.focus = on
            if not on:
                inp.release_all()

        win.push_handlers(on_key_press=on_key_press, on_key_release=on_key_release, on_mouse_press=on_mouse_press,
                          on_mouse_release=on_mouse_release, on_mouse_scroll=on_mouse_scroll, on_close=on_close,
                          on_mouse_motion=lambda x, y, dx, dy: move(x, y),
                          on_mouse_drag=lambda x, y, dx, dy, b, m: move(x, y),
                          on_activate=lambda: focus(True), on_deactivate=lambda: focus(False))

        times, work, pointer = [], [], True
        try:
            if pads:
                try:
                    self.pads.open()
                except Exception as e:                        # the game goes on without them
                    warnings.warn(f"no gamepads: {e!r}")
            game.app = self
            game.load(self)
            self.mixer.start(silent)
            gc.collect()
            gc.freeze()                                       # what load() made stays: the collector needn't walk it again
            t0 = last = fps_t = time.perf_counter()
            fps_n = 0
            while not self.quitting:
                now = time.perf_counter()
                elapsed, last = now - last, now
                win.dispatch_events()
                self.pads.poll()
                if self.want_fullscreen is not None:
                    on = not win.fullscreen if self.want_fullscreen == "toggle" else self.want_fullscreen
                    self.want_fullscreen = None
                    if on != win.fullscreen:
                        win.set_fullscreen(on)
                        win.context.set_vsync(True)
                        inp.release_all()
                        if bar.on and not on:
                            bar.reframe()
                            bar.fit(win._width, win._height)
                if self.want_pointer != pointer:
                    pointer = self.want_pointer
                    win.set_mouse_visible(pointer)
                for _ in range(self.clock.advance(elapsed)):
                    self._tick(game)
                    if self.quitting:
                        break
                fw, fh = area()
                bw, bh = presenter.view(fw, fh)[2:]
                buf.ensure(bw * bh)
                buf.render(lambda pix: self.picture(game, self.clock.alpha, pix, bw, bh))
                win.switch_to()
                win.clear()
                presenter(fw, fh, buf.id.value, bw, bh)
                bar.draw(fw, fh + bar.height())
                work.append(time.perf_counter() - now)
                win.flip()
                times.append(elapsed)
                fps_n += 1
                if now - fps_t >= 0.5:
                    self.fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0
                    del times[:-20000], work[:-20000]
                if seconds and now - t0 > seconds:
                    break
        finally:
            gc.unfreeze()
            game.close()
            self.pads.close()
            self.mixer.close()
            win.close()
        return stats(times[30:], work[30:])


def stats(times, work):
    if not times:
        return {}
    s, w = sorted(times), sorted(work)
    return {"frames": len(s), "fps": len(s) / sum(s), "frame_p50": 1e3 * s[len(s) // 2],
            "frame_p99": 1e3 * s[int(len(s) * 0.99)], "work_p50": 1e3 * w[len(w) // 2],
            "work_p99": 1e3 * w[int(len(w) * 0.99)]}
