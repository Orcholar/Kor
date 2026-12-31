"""One wind for everything: trees, smoke, mist, cloaks and water all ask the same field, so a gust is seen to cross the
scene. The formula is the same on the host (Wind.at) and in kernels (wind_at), and depends only on `Wind`'s numbers."""

from __future__ import annotations

import math

import numpy as np
import warp as wp


@wp.struct
class WindState:
    steady: float       # the push that is always there; the sign is the direction
    gust: float         # how much a passing gust adds
    travel: float       # how far gusts have come, in pixels
    t: float            # seconds, for flutter


@wp.func
def wind_at(w: WindState, x: float):
    """The push at world position x: about −1 … 1, more in a storm. Positive blows right."""
    u = x - w.travel
    s = 0.5 + 0.5 * wp.sin(u * 0.0105 + 1.3 * wp.sin(u * 0.0043))
    d = wp.where(w.steady < 0.0, -1.0, 1.0)
    a = wp.abs(w.steady)
    return d * (a + w.gust * s * s * s + (0.05 + 0.12 * (a + w.gust * s)) * wp.sin(x * 0.11 + w.t * 5.3) * 0.5)


class Wind:
    """Set `steady` and `gust` at any time (they glide there); call update(dt) once a tick."""

    def __init__(self, steady=0.15, gust=0.35, speed=130.0):
        self.steady, self.gust, self.speed = steady, gust, speed
        self.state = WindState()
        self.state.steady, self.state.gust = steady, gust
        self.state.travel = self.state.t = 0.0

    def update(self, dt):
        s, k = self.state, 1 - math.exp(-1.2 * dt)
        s.steady += (self.steady - s.steady) * k
        s.gust += (self.gust - s.gust) * k
        s.travel += (self.speed if s.steady >= 0 else -self.speed) * (0.6 + s.gust) * dt
        s.t += dt

    def at(self, x):
        """wind_at() for numbers or arrays, on the host."""
        s = self.state
        u = np.asarray(x, np.float64) - s.travel
        g = 0.5 + 0.5 * np.sin(u * 0.0105 + 1.3 * np.sin(u * 0.0043))
        a = abs(s.steady)
        return (-1.0 if s.steady < 0 else 1.0) * (a + s.gust * g ** 3 + (0.05 + 0.12 * (a + s.gust * g))
                                                  * np.sin(np.asarray(x, np.float64) * 0.11 + s.t * 5.3) * 0.5)
