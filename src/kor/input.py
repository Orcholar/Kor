"""Input as named actions: `inp.bind("jump", "space", "w")`, then `inp.pressed("jump")`, `inp.down("jump")`.

Edges (pressed/released) live until a simulation tick has seen them, so a quick tap is never lost on a frame without
a tick, nor seen twice on a frame with several. Nothing here imports pyglet: tests and replays call key_down/key_up."""

from __future__ import annotations


class Input:
    def __init__(self):
        self.bindings: dict[str, tuple[str, ...]] = {}
        self.held: set[str] = set()
        self._pressed: set[str] = set()
        self._released: set[str] = set()
        self.mouse = (0.0, 0.0)                               # canvas pixels, y down
        self.wheel = 0.0

    def bind(self, action, *keys):
        """Keys are lower-case names: 'a', '1', 'space', 'left', 'escape', 'mouse_left', 'mouse_right' …"""
        self.bindings[action] = keys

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

    # what the window (or a test) feeds
    def key_down(self, key):
        if key not in self.held:                              # ignore auto-repeat
            self.held.add(key)
            self._pressed.add(key)

    def key_up(self, key):
        if key in self.held:
            self.held.discard(key)
            self._released.add(key)

    def release_all(self):
        """The window lost focus: no key-up events will arrive."""
        for k in list(self.held):
            self.key_up(k)

    def end_tick(self):
        self._pressed.clear()
        self._released.clear()
        self.wheel = 0.0
