"""Secondary spring-damped motion: verlet chains for cloaks, coat tails, scarves and hair."""

from __future__ import annotations

import math

import numpy as np


class VerletChain:
    """A hanging chain of point masses driven by a moving anchor, gravity, wind and drag.

    Integrated with Verlet steps and distance constraints (Jakobsen relaxation). Coordinates
    are anatomical stature units (x forward, y up); wind > 0 blows toward +x.
    """

    def __init__(self, anchor, segments: int, length: float, direction=(-0.35, -1.0),
                 damping: float = 0.965, gravity: float = 9.0, stiffness: float = 1.0,
                 spread: float = 0.0):
        self.n = segments + 1
        self.seg = length / segments
        d = np.asarray(direction, float)
        d = d / (np.hypot(*d) or 1.0)
        self.pos = np.array([np.asarray(anchor, float) + d * self.seg * i for i in range(self.n)])
        self.prev = self.pos.copy()
        self.damping = damping
        self.gravity = gravity
        self.stiffness = stiffness
        self.spread = spread  # sideways drift per segment (e.g. cloth blown back)

    def step(self, anchor, dt: float, wind=(0.0, 0.0), accel=(0.0, 0.0), iterations: int = 6,
             floor: float | None = None) -> None:
        dt = min(dt, 1 / 30)
        vel = (self.pos - self.prev) * self.damping
        self.prev = self.pos.copy()
        a = np.array([wind[0] + accel[0], wind[1] - self.gravity + accel[1]])
        self.pos[1:] = self.pos[1:] + vel[1:] + a * dt * dt
        self.pos[0] = anchor
        self.prev[0] = anchor
        for _ in range(iterations):
            self.pos[0] = anchor
            for i in range(self.n - 1):
                d = self.pos[i + 1] - self.pos[i]
                dist = float(math.hypot(d[0], d[1])) or 1e-9
                diff = (dist - self.seg) / dist
                if i == 0:
                    self.pos[i + 1] -= d * diff
                else:
                    self.pos[i] += d * 0.5 * diff * self.stiffness
                    self.pos[i + 1] -= d * 0.5 * diff * self.stiffness
            if floor is not None:
                self.pos[:, 1] = np.maximum(self.pos[:, 1], floor)

    @property
    def points(self) -> np.ndarray:
        return self.pos.copy()
