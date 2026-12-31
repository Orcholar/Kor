"""The smallest kor game: walk a square around with A/D or the arrows, jump with space, click for sparks."""

import numpy as np

from kor.app import App, Game
from kor.font import add_font, text
from kor.particles import Particles
from kor.sprites import Sheet, SpriteBatch


class Hello(Game):
    def load(self, app):
        app.input.bind("left", "a", "left")
        app.input.bind("right", "d", "right")
        app.input.bind("jump", "space", "w", "up")
        app.input.bind("spark", "mouse_left")
        app.input.bind("quit", "escape")
        self.sheet = Sheet()
        body = np.zeros((14, 10, 4), np.uint8)
        body[:] = (230, 170, 90, 255)
        body[3:5, 6:8] = (30, 25, 40, 255)
        self.sheet.add("body", body)
        add_font(self.sheet)
        self.sheet.build(app.canvas.dev)
        self.batch, self.hud = SpriteBatch(self.sheet), SpriteBatch(self.sheet, lit=0)
        self.sparks = Particles(glow=True)
        self.x, self.y, self.vy, self.face = 160.0, 150.0, 0.0, 1

    def update(self, dt):
        inp = self.app.input
        if inp.pressed("quit"):
            self.app.quit()
        d = inp.axis("left", "right")
        self.face = d or self.face
        self.x += d * 90 * dt
        if inp.pressed("jump") and self.y >= 150:
            self.vy = -200
        self.vy += 600 * dt
        self.y = min(150.0, self.y + self.vy * dt)
        if inp.pressed("spark"):
            self.sparks.emit(40, *inp.mouse, color=(1, 0.6, 0.2), gravity=120, floor=150)
        self.sparks.update(dt)

    def draw(self, cv, alpha):
        cv.clear((0.07, 0.07, 0.13))
        self.batch.begin()
        self.batch.rect(0, 150, cv.W, 30, (0.35, 0.4, 0.35))
        self.batch.draw("body", self.x, self.y, flip=self.face < 0)
        self.batch.flush(cv)
        cv.light((0.25, 0.25, 0.4), [(self.x, self.y - 10, 90, 1.0, 0.7, 0.4)])
        self.sparks.flush(cv)
        self.hud.begin()
        text(self.hud, "A/D walk   space jump   click sparks", cv.W / 2, 8, align=0.5)
        self.hud.flush(cv)


if __name__ == "__main__":
    print(App("hello pixels", canvas=(320, 180), window=(1280, 720)).run(Hello()))
