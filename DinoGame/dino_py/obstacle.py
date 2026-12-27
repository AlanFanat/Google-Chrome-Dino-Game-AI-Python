from __future__ import annotations

from typing import Any

from . import state


class Obstacle:
    def __init__(self, t: int) -> None:
        self.pos_x: float = float(state.width)
        self.type: int = t
        if self.type == 0:  # small cactus
            self.w: int = 40
            self.h: int = 80
        elif self.type == 1:  # big cactus
            self.w = 60
            self.h = 120
        elif self.type == 2:  # small cacti
            self.w = 120
            self.h = 80
        else:
            self.w = 40
            self.h = 80

    def show(self, surface: Any) -> None:
        """Draw the cactus sprite."""
        if self.type == 0:
            sprite = state.small_cactus
        elif self.type == 1:
            sprite = state.big_cactus
        elif self.type == 2:
            sprite = state.many_small_cactus
        else:
            return

        x = self.pos_x - sprite.get_width() / 2
        y = state.height - state.ground_height - sprite.get_height()
        surface.blit(sprite, (int(x), int(y)))

    def move(self, speed: float) -> None:
        """Move the obstacle to the left."""
        self.pos_x -= speed

    def collided(
        self,
        player_x: float,
        player_y: float,
        player_width: float,
        player_height: float,
    ) -> bool:
        """Return whether the player collides with this obstacle."""
        player_left = player_x - player_width / 2
        player_right = player_x + player_width / 2
        this_left = self.pos_x - self.w / 2
        this_right = self.pos_x + self.w / 2

        if (player_left <= this_right and player_right >= this_left) or (
            this_left <= player_right and this_right >= player_left
        ):
            player_down = player_y - player_height / 2
            this_up = self.h
            if player_down <= this_up:
                return True
        return False
