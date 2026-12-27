from __future__ import annotations

from typing import Any

from . import state


class Bird:
    def __init__(self, bird_type: int) -> None:
        self.w: float = 60.0
        self.h: float = 50.0
        self.pos_x: float = float(state.width)
        self.pos_y: float = 0.0
        self.flap_count: int = 0
        self.type_of_bird: int = bird_type

        if bird_type == 0:  # flying low
            self.pos_y = 10.0 + self.h / 2.0
        elif bird_type == 1:  # flying middle
            self.pos_y = 100.0
        elif bird_type == 2:  # flying high
            self.pos_y = 180.0

    def show(self, surface: Any) -> None:
        """Draw the animated bird sprite."""
        self.flap_count += 1

        sprite = state.bird if self.flap_count < 0 else state.bird1
        x = self.pos_x - sprite.get_width() / 2
        y = state.height - state.ground_height - (self.pos_y + sprite.get_height() - 20)
        surface.blit(sprite, (int(x), int(y)))

        if self.flap_count > 15:
            self.flap_count = -15

    def move(self, speed: float) -> None:
        """Move the bird to the left."""
        self.pos_x -= speed

    def collided(
        self,
        player_x: float,
        player_y: float,
        player_width: float,
        player_height: float,
    ) -> bool:
        """Return whether the bird collides with the player."""
        player_left = player_x - player_width / 2
        player_right = player_x + player_width / 2
        this_left = self.pos_x - self.w / 2
        this_right = self.pos_x + self.w / 2

        if (player_left <= this_right and player_right >= this_left) or (
            this_left <= player_right and this_right >= player_left
        ):
            player_up = player_y + player_height / 2
            player_down = player_y - player_height / 2
            this_up = self.pos_y + self.h / 2
            this_down = self.pos_y - self.h / 2
            if player_down <= this_up and player_up >= this_down:
                return True
        return False
