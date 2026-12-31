"""Input as named actions: `inp.bind("jump", "space", "w", "pad_a")`, then `inp.pressed("jump")`, `inp.down("jump")`.

Edges (pressed/released) live until a simulation tick has seen them, so a quick tap is never lost on a frame without
a tick, nor seen twice on a frame with several. Nothing here imports pyglet: tests and replays call key_down/key_up.

Gamepad buttons, triggers and stick directions are keys like any other (kor.pads feeds them): pad_a b x y, pad_lb rb
lt rt ls rs, pad_start, pad_back, pad_up down left right, pad_l_left … (left stick), pad_r_left … (right stick)."""

from __future__ import annotations

import math

PAD = "pad_"
_LABELS = {"mouse_left": "Left click", "mouse_right": "Right click", "mouse_middle": "Middle click",
           "escape": "Esc", "pad_l": "L-stick", "pad_r": "R-stick", "pad_ls": "L-stick press",
           "pad_rs": "R-stick press", "pad_up": "D-pad up", "pad_down": "D-pad down", "pad_left": "D-pad left",
           "pad_right": "D-pad right", "pageup": "Page up", "pagedown": "Page down", "capslock": "Caps lock",
           "numlock": "Num lock", "scrolllock": "Scroll lock", "lalt": "Left Alt", "ralt": "Right Alt",
           "lwindows": "Left Win", "rwindows": "Right Win",
           "ampersand": "&", "apostrophe": "'", "asciicircum": "^", "asciitilde": "~", "asterisk": "*", "at": "@",
           "backslash": "\\", "bar": "|", "braceleft": "{", "braceright": "}", "bracketleft": "[", "bracketright": "]",
           "colon": ":", "comma": ",", "dollar": "$", "doublequote": '"', "equal": "=", "exclamation": "!", "greater": ">",
           "less": "<", "minus": "-", "parenleft": "(", "parenright": ")", "percent": "%", "period": ".", "plus": "+",
           "pound": "#", "question": "?", "quoteleft": "`", "semicolon": ";", "slash": "/", "underscore": "_",
           "num_add": "Num +", "num_subtract": "Num -", "num_multiply": "Num *", "num_divide": "Num /",
           "num_decimal": "Num .", "num_separator": "Num ,", "num_equal": "Num ="}


def key_label(key):
    """A key's name for people: 'space' → 'Space', 'bracketleft' → '[', 'pad_lb' → 'LB', 'pad_l_up' → 'L-stick up'."""
    if key in _LABELS:
        return _LABELS[key]
    if key.startswith(("pad_l_", "pad_r_")):
        return f"{_LABELS[key[:5]]} {key[6:]}"
    if key.startswith(PAD):
        s = key[len(PAD):]
        return s.upper() if len(s) <= 2 else s.capitalize()
    return key.replace("_", " ").capitalize()


class Input:
    DEADZONE = 0.2                                            # of a stick's travel; the rest is stretched to 0 … 1

    def __init__(self):
        self.bindings: dict[str, tuple[str, ...]] = {}
        self.defaults: dict[str, tuple[str, ...]] = {}
        self.held: set[str] = set()
        self._pressed: set[str] = set()
        self._released: set[str] = set()
        self.mouse = (0.0, 0.0)                               # canvas pixels, y down
        self.wheel = 0.0
        self.sticks = {"left": (0.0, 0.0), "right": (0.0, 0.0)}
        self.device = "keys"                                  # what was used last: "keys" (and mouse) or "pad"
        self.listening = False
        self.heard: str | None = None

    def bind(self, action, *keys):
        """Keys are lower-case names: 'a', '1', 'space', 'left', 'escape', 'mouse_left', 'mouse_right', 'pad_a' …"""
        self.bindings[action] = self.defaults[action] = keys

    def _keys(self, action):
        try:
            return self.bindings[action]
        except KeyError:
            raise KeyError(f"no such action: {action!r} (bind it first)") from None

    # what the app asks
    def down(self, action):
        return any(k in self.held for k in self._keys(action))

    def pressed(self, action):
        return any(k in self._pressed for k in self._keys(action))

    def released(self, action):
        return any(k in self._released for k in self._keys(action))

    def axis(self, negative, positive):
        return int(self.down(positive)) - int(self.down(negative))

    def stick(self, side="left"):
        """(x, y) of an analog stick, y down like the canvas; (0, 0) inside the dead zone, length at most 1."""
        x, y = self.sticks[side]
        r = math.hypot(x, y)
        if r <= self.DEADZONE:
            return 0.0, 0.0
        k = min(1.0, (r - self.DEADZONE) / (1 - self.DEADZONE)) / r
        return x * k, y * k

    # the player's own bindings
    def label(self, action, device=None):
        """The action's first key on a device ("keys" or "pad"; the one used last by default), for prompts."""
        pad = (device or self.device) == "pad"
        return next((key_label(k) for k in self._keys(action) if k.startswith(PAD) == pad), "")

    def listen(self):
        """The next key goes to `heard` instead of the game: for a "press a key" prompt."""
        self.listening, self.heard = True, None

    def rebind(self, action, key, among=()):
        """Give the action this key in place of its others of the same device (keyboard and mouse, or pad). An action
        in `among` that had the key loses it; if that was its only one there, it gets this action's old key."""
        pad = key.startswith(PAD)
        old = [k for k in self._keys(action) if k.startswith(PAD) == pad]
        for other in among:
            if other != action and key in self._keys(other):
                left = [k for k in self.bindings[other] if k != key]
                if old and not any(k.startswith(PAD) == pad for k in left):
                    left.append(old[0])
                self.bindings[other] = tuple(left)
        self.bindings[action] = (key, *(k for k in self.bindings[action] if k.startswith(PAD) != pad))

    def custom(self):
        """The bindings that differ from the defaults, ready for JSON."""
        return {a: list(k) for a, k in self.bindings.items() if k != self.defaults[a]}

    def apply(self, custom):
        """Start from the defaults and put saved custom() bindings on top; skips what no longer makes sense."""
        self.bindings = dict(self.defaults)
        for a, keys in (custom.items() if isinstance(custom, dict) else ()):
            if a in self.defaults and isinstance(keys, (list, tuple)) and all(isinstance(k, str) for k in keys):
                self.bindings[a] = tuple(keys)

    # what the window, a pad or a test feeds
    def key_down(self, key):
        if key in self.held:                                  # ignore auto-repeat
            return
        self.held.add(key)
        self.device = "pad" if key.startswith(PAD) else "keys"
        if self.listening:
            self.listening, self.heard = False, key
        else:
            self._pressed.add(key)

    def key_up(self, key):
        if key in self.held:
            self.held.discard(key)
            self._released.add(key)

    def release_all(self):
        """The window lost focus: no key-up events will arrive."""
        for k in list(self.held):
            self.key_up(k)
        self.sticks = {k: (0.0, 0.0) for k in self.sticks}

    def end_tick(self):
        self._pressed.clear()
        self._released.clear()
        self.wheel = 0.0
