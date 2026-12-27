from __future__ import annotations

import math
import random
from typing import Any

from . import state


class Ground:
    """Decorative dots/dashes scrolling along the ground."""

    def __init__(self) -> None:
        self.pos_x: float = float(state.width)
        self.pos_y: float = float(
            state.height
            - math.floor(random.uniform(state.ground_height - 20, state.ground_height + 30))
        )
        self.w: int = math.floor(random.uniform(1, 10))

    def show(self, surface: Any) -> None:
        import pygame

        pygame.draw.line(
            surface,
            (0, 0, 0),
            (int(self.pos_x), int(self.pos_y)),
            (int(self.pos_x + self.w), int(self.pos_y)),
            3,
        )

    def move(self, speed: float) -> None:
        self.pos_x -= speed
