"""A small complete kor game: walk with A/D, the arrows or a pad's stick, jump, click for sparks. Esc or Start opens
a menu with volume and key settings, which are remembered."""

import numpy as np

from kor.app import App, Game
from kor.font import add_font, text
from kor.menu import Action, KeyBind, Menu, Slider, Toggle
from kor.particles import Particles
from kor.sound import SR, Sound
from kor.sprites import Sheet, SpriteBatch
from kor.store import Settings, Store

GROUND = 150


def blip(hz, seconds=0.08):
    t = np.arange(int(SR * seconds)) / SR
    return Sound(np.sin(2 * np.pi * hz * t) * np.exp(-40 * t) * 0.4)


class Hello(Game):
    def __init__(self, store=None):
        self.store = store or Store("kor hello")

    def load(self, app):
        inp = app.input
        inp.bind("left", "a", "left", "pad_left")
        inp.bind("right", "d", "right", "pad_right")
        inp.bind("jump", "space", "w", "up", "pad_a")
        inp.bind("spark", "mouse_left", "pad_x")
        inp.bind("menu", "escape", "pad_start")
        self.settings = Settings(self.store, volume=0.8, rumble=True, keys={})
        inp.apply(self.settings.keys)
        self.sheet = Sheet()
        body = np.zeros((14, 10, 4), np.uint8)
        body[:] = (230, 170, 90, 255)
        body[3:5, 6:8] = (30, 25, 40, 255)
        self.sheet.add("body", body)
        add_font(self.sheet)
        self.sheet.build(app.canvas.dev)
        self.batch, self.hud = SpriteBatch(self.sheet), SpriteBatch(self.sheet, lit=0)
        self.sparks = Particles(glow=True)
        self.sounds = {"move": blip(500), "ok": blip(800), "change": blip(650), "back": blip(350), "jump": blip(250, 0.2)}
        self.volume(self.settings.volume)
        actions = ("left", "right", "jump", "spark")
        keys = Menu("Keys", [*(KeyBind(a.capitalize(), inp, a, among=actions) for a in actions),
                             Action("Defaults", lambda: inp.apply({})), Action("Back", lambda: False)])
        self.menu = Menu("Paused", [Action("Resume", lambda: False), Slider("Volume", self.settings, "volume", self.volume),
                                    Toggle("Rumble", self.settings, "rumble"), Action("Keys", keys),
                                    Action("Quit", self.leave)], sound=self.play)
        self.paused = False
        self.x = self.px = 160.0
        self.y = self.py = float(GROUND)
        self.vy, self.face = 0.0, 1

    def volume(self, v):
        self.app.mixer.sfx = v

    def play(self, name):
        self.app.mixer.play(self.sounds[name])

    def save(self):
        self.settings.keys = self.app.input.custom()
        self.settings.save()

    def leave(self):
        self.save()
        self.app.quit()

    def update(self, dt):
        inp = self.app.input
        self.px, self.py = self.x, self.y
        if self.paused:
            self.paused = self.menu.update(inp, dt)
            if not self.paused:
                self.save()
            return
        if inp.pressed("menu"):
            self.paused = True
            return
        d = inp.axis("left", "right") or inp.stick("left")[0]
        self.face = (d > 0) - (d < 0) or self.face
        self.x = min(310.0, max(10.0, self.x + d * 90 * dt))
        if inp.pressed("jump") and self.y >= GROUND:
            self.vy = -200
            self.play("jump")
        self.vy += 600 * dt
        if self.y < GROUND <= self.y + self.vy * dt and self.settings.rumble:
            self.app.pads.rumble(0.3, seconds=0.08)
        self.y = min(float(GROUND), self.y + self.vy * dt)
        if self.y >= GROUND:
            self.vy = 0.0
        if inp.pressed("spark"):
            at = (self.x, self.y - 16) if inp.device == "pad" else inp.mouse
            self.sparks.emit(40, *at, color=(1, 0.6, 0.2), gravity=120, floor=GROUND)
        self.sparks.update(dt)

    def draw(self, cv, alpha):
        inp = self.app.input
        x, y = self.px + (self.x - self.px) * alpha, self.py + (self.y - self.py) * alpha
        cv.clear((0.07, 0.07, 0.13))
        self.batch.begin()
        self.batch.rect(0, GROUND, cv.W, 30, (0.35, 0.4, 0.35))
        self.batch.draw("body", x, y, flip=self.face < 0)
        self.batch.flush(cv)
        cv.light((0.25, 0.25, 0.4), [(x, y - 10, 90, 1.0, 0.7, 0.4)])
        self.sparks.flush(cv)
        self.hud.begin()
        if self.paused:
            self.hud.rect(0, 0, cv.W, cv.H, (0.03, 0.02, 0.06), 0.6)
            self.menu.draw(self.hud, cv.W / 2, 28)
        else:                                                 # the prompts follow the player's keys and device
            tips = "   ".join(f"{inp.label(a)}: {what}" for a, what in (("jump", "jump"), ("spark", "sparks"), ("menu", "menu")))
            text(self.hud, tips, cv.W / 2, 8, align=0.5)
        self.hud.flush(cv)


if __name__ == "__main__":
    print(App("hello pixels", canvas=(320, 180), window=(1280, 720)).run(Hello()))
