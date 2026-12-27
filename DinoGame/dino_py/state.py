from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .bird import Bird
    from .ground import Ground
    from .obstacle import Obstacle
    from .player import Player
    from .population import Population

# Paths resolved relative to the project root (parent of dino_py/).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"

# Global NEAT state (mirrors globals in DinoGame.pde).
next_connection_no: int = 1000
pop: Population | None = None
frame_speed: int = 60

show_best_each_gen: bool = False
up_to_gen: int = 0
gen_player_temp: Player | None = None

show_nothing: bool = False

# Screen dimensions (normal window by default).
width: int = 1400
height: int = 720

# World & physics globals.
obstacles: list[Obstacle] = []
birds: list[Bird] = []
grounds: list[Ground] = []

obstacle_timer: int = 0
minimum_time_between_obstacles: int = 60
random_addition: int = 0
ground_counter: int = 0
speed: float = 10.0

ground_height: int = 250
player_xpos: int = 150

obstacle_history: list[int] = []
random_addition_history: list[int] = []

# Loaded pygame surfaces (populated by main.load_sprites()).
dino_run1: Any = None
dino_run2: Any = None
dino_jump: Any = None
dino_duck: Any = None
dino_duck1: Any = None
small_cactus: Any = None
big_cactus: Any = None
many_small_cactus: Any = None
bird: Any = None
bird1: Any = None
