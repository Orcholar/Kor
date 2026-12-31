"""Gamepads: every connected pad feeds the app's `Input`, as keys named pad_… and as analog sticks.

App.run() opens and polls this; a game only binds: `inp.bind("jump", "space", "pad_a")`, `inp.stick("left")`.
Pads can come and go while the game runs. pyglet reads the hardware (XInput, DirectInput, evdev, macOS)."""

from __future__ import annotations

import math

BUTTONS = {"a": "a", "b": "b", "x": "x", "y": "y", "back": "back", "start": "start", "guide": "guide",
           "leftshoulder": "lb", "rightshoulder": "rb", "leftstick": "ls", "rightstick": "rs"}
ON, OFF = 0.5, 0.35                                           # a stick or trigger becomes a key at ON, lets go at OFF
MOVED = 0.12                                                  # a stick that moves this far is in use


class Pads:
    def __init__(self, inp):
        self.inp = inp
        self.pads = []                                        # connected controllers, the one used last at the end
        self.focus = True                                     # pads report even while another window is in front
        self.manager = self._pump = None
        self._seen = {}                                       # where each stick was when it last counted as used

    # ── the hardware side ──
    def open(self, manager=None):
        """Call after the window is open. manager: pyglet's ControllerManager unless given."""
        if manager is None:
            import pyglet
            from pyglet.input import ControllerManager        # looks through the devices: may take most of a second
            manager = ControllerManager()
            # pyglet queues what its reader threads see; only its own event loop would hand it out
            self._pump = pyglet.app.platform_event_loop.dispatch_posted_events
        self.manager = manager
        manager.push_handlers(on_connect=self.connect, on_disconnect=self.disconnect)
        for c in manager.get_controllers():
            self.connect(c)

    def poll(self):
        """Once a frame, on the main thread."""
        if self._pump is not None:
            self._pump()
        for c in self.pads:
            read = getattr(c.device, "_dispatch_events", None)   # DirectInput waits for pyglet's loop to ask
            if read is not None:
                read()

    def connect(self, c):
        if c in self.pads:
            return
        try:
            c.open()
        except Exception:                                     # taken by another program: play on without it
            return
        c.push_handlers(on_button_press=self._press, on_button_release=self._release, on_stick_motion=self._stick,
                        on_dpad_motion=self._dpad, on_trigger_motion=self._trigger)
        self.pads.append(c)

    def disconnect(self, c):
        if c in self.pads:
            self.pads.remove(c)
            c.remove_handlers(on_button_press=self._press, on_button_release=self._release,
                              on_stick_motion=self._stick, on_dpad_motion=self._dpad,
                              on_trigger_motion=self._trigger)
            self.release()

    def close(self):
        for c in list(self.pads):
            self.stop_rumble(c)
            self.disconnect(c)
            try:
                c.close()
            except Exception:
                pass
        if self.manager is not None:
            self.manager.remove_handlers(on_connect=self.connect, on_disconnect=self.disconnect)
            self.manager = self._pump = None

    # ── what arrives ──
    def _set(self, key, on):
        (self.inp.key_down if on else self.inp.key_up)(f"pad_{key}")

    def _analog(self, key, v):
        """An analog value as a key; between OFF and ON it stays what it was, so it can't flutter."""
        if v >= ON:
            self._set(key, True)
        elif v < OFF:
            self._set(key, False)

    def _press(self, c, name):
        if self.focus and name in BUTTONS:
            self.pads.append(self.pads.pop(self.pads.index(c)))   # rumble goes to the pad in use
            self._set(BUTTONS[name], True)

    def _release(self, c, name):
        if name in BUTTONS:
            self._set(BUTTONS[name], False)

    def _stick(self, c, name, v):
        if not self.focus:
            return
        x, y, side = v[0], -v[1], "left" if name == "leftstick" else "right"
        self.inp.sticks[side] = (x, y)
        # A stick that moves makes the pad the device in use, before it is far enough to be a key. Held still, it only
        # trembles: that doesn't count, or prompts would flicker while the mouse is moved.
        if math.dist(self._seen.get(side, (0.0, 0.0)), (x, y)) > MOVED:
            self._seen[side] = x, y
            if math.hypot(x, y) > self.inp.DEADZONE:
                self.inp.device = "pad"
        for d, a in (("left", -x), ("right", x), ("up", -y), ("down", y)):
            self._analog(f"{side[0]}_{d}", a)

    def _dpad(self, c, v):
        if not self.focus:
            return
        x, y = v[0], v[1]
        now = getattr(c.device, "controls", None)
        if isinstance(now, dict) and "dpleft" in now:         # XInput: going right → left at once, v says centred
            x = bool(now["dpright"].value) - bool(now["dpleft"].value)
            y = bool(now["dpup"].value) - bool(now["dpdown"].value)
        for d, on in (("left", x < -0.5), ("right", x > 0.5), ("up", y > 0.5), ("down", y < -0.5)):
            self._set(d, on)

    def _trigger(self, c, name, v):
        if self.focus:
            self._analog("lt" if name == "lefttrigger" else "rt", v)

    def release(self):
        for k in [k for k in self.inp.held if k.startswith("pad_")]:
            self.inp.key_up(k)
        self.inp.sticks = {"left": (0.0, 0.0), "right": (0.0, 0.0)}

    # ── what goes back ──
    def rumble(self, strong=0.5, weak=0.0, seconds=0.2):
        """Shake the pad used last: the strong (low) and the weak (high) motor, 0 … 1. Without a pad, nothing."""
        if self.pads and self.focus and self.inp.device == "pad":
            if strong > 0:
                self.pads[-1].rumble_play_strong(strong, seconds)
            if weak > 0:
                self.pads[-1].rumble_play_weak(weak, seconds)

    @staticmethod
    def stop_rumble(c):
        try:
            c.rumble_stop_strong()
            c.rumble_stop_weak()
        except Exception:
            pass
