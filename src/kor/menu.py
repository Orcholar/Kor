"""Menus for the pixel look, worked by keyboard, mouse or pad.

    menu = Menu("Paused", [Action("Resume", lambda: False), Slider("Music", settings, "music"),
                           Toggle("Screen shake", settings, "shake"), Action("Keys", keys_menu)])
    if not menu.update(app.input, dt): ...     # each tick; False once it was left
    menu.draw(batch, x, y)                     # x is the middle; the batch's sheet needs add_font()

Slider, Toggle and Choice change an attribute of any object and then call change(value), if given."""

from __future__ import annotations

from .font import HEIGHT, text, width

KEYS = {"menu_up": ("up", "w", "pad_up", "pad_l_up"), "menu_down": ("down", "s", "pad_down", "pad_l_down"),
        "menu_left": ("left", "a", "pad_left", "pad_l_left"), "menu_right": ("right", "d", "pad_right", "pad_l_right"),
        "menu_ok": ("enter", "space", "pad_a"), "menu_back": ("escape", "pad_b"), "menu_click": ("mouse_left",)}


class Item:
    def __init__(self, label):
        self.label = label

    def value(self):
        """Text at the right end of the row."""
        return ""

    def press(self, menu):
        """Enter, A or a click. Returns the sound to make, if any."""

    def adjust(self, menu, d):
        """Left (−1) or right (+1). Returns the sound to make, if any."""


class Action(Item):
    """do: a function, or a Menu to open. A function may return a Menu to open, or False to leave this one."""

    def __init__(self, label, do):
        super().__init__(label)
        self.do = do

    def press(self, menu):
        r = self.do if isinstance(self.do, Menu) else self.do()
        if isinstance(r, Menu):
            menu.open(r)
        elif r is False:
            menu.closing = True
        return "ok"


class _Attr(Item):
    def __init__(self, label, obj, attr, change=None):
        super().__init__(label)
        self.obj, self.attr, self.change = obj, attr, change

    def get(self):
        return getattr(self.obj, self.attr)

    def set(self, v):
        if v == self.get():
            return None
        setattr(self.obj, self.attr, v)
        if self.change is not None:
            self.change(v)
        return "change"


class Toggle(_Attr):
    def value(self):
        return "on" if self.get() else "off"

    def press(self, menu):
        return self.set(not self.get())

    def adjust(self, menu, d):
        return self.set(d > 0)


class Choice(_Attr):
    """options: the values themselves, or (value, text) pairs."""

    def __init__(self, label, obj, attr, options, change=None):
        super().__init__(label, obj, attr, change)
        self.options = [o if isinstance(o, tuple) else (o, str(o)) for o in options]

    def _at(self):
        return next((i for i, (v, _) in enumerate(self.options) if v == self.get()), 0)

    def value(self):
        return f"< {self.options[self._at()][1]} >"

    def press(self, menu):
        return self.adjust(menu, 1)

    def adjust(self, menu, d):
        return self.set(self.options[(self._at() + d) % len(self.options)][0])


class Slider(_Attr):
    BAR = 60

    def __init__(self, label, obj, attr, change=None, low=0.0, high=1.0, steps=10):
        super().__init__(label, obj, attr, change)
        self.low, self.high, self.steps = low, high, steps

    @property
    def part(self):
        """How far along, 0 … 1."""
        return min(1.0, max(0.0, (self.get() - self.low) / (self.high - self.low)))

    def slide(self, part):
        n = min(self.steps, max(0, round(part * self.steps)))
        return self.set(round(self.low + (self.high - self.low) * n / self.steps, 6))

    def adjust(self, menu, d):
        return self.slide((round(self.part * self.steps) + d) / self.steps)


class KeyBind(Item):
    """Shows an action's key on the device in use; pressed, it takes the next key. Esc keeps the old one.
    among: the actions that mustn't share a key with it."""

    def __init__(self, label, inp, action, among=(), change=None):
        super().__init__(label)
        self.inp, self.action, self.among, self.change = inp, action, among, change
        self.waiting = False

    def value(self):
        return "press a key" if self.waiting else self.inp.label(self.action) or "-"

    def press(self, menu):
        self.waiting = True
        self.inp.listen()
        return "ok"

    def hear(self):
        """Called each tick while waiting. Returns a sound once a key has come."""
        if self.inp.listening:
            return None
        self.waiting, key = False, self.inp.heard
        self.inp.heard = None
        if key is None or key == "escape":
            return "back"
        self.inp.rebind(self.action, key, self.among)
        if self.change is not None:
            self.change(key)
        return "change"


class Menu:
    ROW, DELAY, EVERY = 14, 0.35, 0.09                        # pixels; seconds until a held key repeats, and between

    def __init__(self, title, items, width=200, sound=None, color=(0.96, 0.94, 0.88), accent=(1.0, 0.78, 0.38)):
        """sound(name): "move", "ok", "change" or "back"."""
        self.title, self.items, self.width, self.sound = title, list(items), width, sound
        self.color, self.accent = color, accent
        self.at, self.child, self.closing = 0, None, False
        self.hold = 0.0
        self.mouse = self.top = None                          # the pointer last tick; where draw() put the first row
        self.dragging = None

    def open(self, menu):
        menu.reset()
        menu.sound = menu.sound or self.sound
        self.child = menu

    def reset(self):
        """Back to the first row, as when it is opened anew."""
        self.at, self.child, self.closing, self.mouse, self.dragging, self.top = 0, None, False, None, None, None

    def _say(self, name):
        if name and self.sound is not None:
            self.sound(name)

    def update(self, inp, dt):
        """One tick. False once the menu was left (it is ready to be shown again)."""
        for a, keys in KEYS.items():
            if a not in inp.bindings:
                inp.bind(a, *keys)
        if self.child is not None:
            if not self.child.update(inp, dt):
                self.child = None
                self.mouse = inp.mouse                        # the pointer rests: it mustn't grab the selection
            return True
        item = self.items[self.at]
        if getattr(item, "waiting", False):
            self._say(item.hear())
            return True
        if inp.pressed("menu_back"):
            self._say("back")
            self.reset()
            return False
        self._keys(inp, dt)
        self._pointer(inp)
        if self.closing:
            self.reset()
            return False
        return True

    def _keys(self, inp, dt):
        v, h = inp.axis("menu_up", "menu_down"), inp.axis("menu_left", "menu_right")
        fresh = any(inp.pressed(a) for a in ("menu_up", "menu_down", "menu_left", "menu_right"))
        self.hold = self.DELAY if fresh else self.hold - dt
        if (v or h) and (fresh or self.hold <= 0):
            if not fresh:
                self.hold = self.EVERY
            if v:
                self.at = (self.at + v) % len(self.items)
                self._say("move")
            else:
                self._say(self.items[self.at].adjust(self, h))
        if inp.pressed("menu_ok"):
            self._say(self.items[self.at].press(self))

    def _pointer(self, inp):
        if self.top is None or self.child is not None:        # not drawn yet
            return
        (mx, my), (x, y) = inp.mouse, self.top
        i = int((my - y) // self.ROW)
        over = i if 0 <= i < len(self.items) and abs(mx - x) <= self.width / 2 else None
        click = inp.pressed("menu_click")
        if over is not None and over != self.at and (click or (self.mouse not in (None, inp.mouse) and not self.dragging)):
            self.at = over
            self._say("move")
        self.mouse = inp.mouse
        if click and over is not None:
            it = self.items[over]
            if isinstance(it, Slider):
                self.dragging = it
            else:
                self._say(it.press(self))
        if self.dragging is not None:
            if click or inp.down("menu_click"):
                left = x + self.width / 2 - Slider.BAR
                self._say(self.dragging.slide((mx - left) / Slider.BAR))
            else:
                self.dragging = None

    @property
    def height(self):
        return 26 + self.ROW * len(self.items)

    def draw(self, batch, x, y):
        """The title at y, the rows below it, centred on x. An open submenu takes its place."""
        if self.child is not None:
            return self.child.draw(batch, x, y)
        text(batch, self.title, x, y, self.accent, align=0.5, scale=2)
        self.top = (x, y + 26)
        x0, x1 = int(x - self.width / 2), int(x + self.width / 2)
        for i, it in enumerate(self.items):
            ry, on = y + 26 + i * self.ROW, i == self.at
            ty = ry + (self.ROW - HEIGHT) // 2
            col = self.accent if on else self.color
            if on:
                batch.rect(x0 - 6, ry, x1 - x0 + 12, self.ROW, self.accent, 0.14)
            v = it.value()
            alone = not v and not isinstance(it, Slider)
            text(batch, it.label, x if alone else x0, ty, col, align=0.5 if alone else 0.0)
            if isinstance(it, Slider):
                batch.rect(x1 - Slider.BAR, ty + 1, Slider.BAR, 5, (0.0, 0.0, 0.0), 0.6)
                batch.rect(x1 - Slider.BAR, ty + 1, round(Slider.BAR * it.part), 5, col)
            elif v:
                text(batch, v, x1 - width(batch.sheet, v), ty, col)
