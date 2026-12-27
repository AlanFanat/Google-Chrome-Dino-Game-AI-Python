from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any

# Support running both as `python dino_py/main.py` and `python -m dino_py.main`
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pygame

from dino_py import state
from dino_py.bird import Bird
from dino_py.ground import Ground
from dino_py.obstacle import Obstacle
from dino_py.population import Population

WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 720
POPULATION_SIZE = 500


def load_sprites() -> None:
    """Load the 10 sprites referenced by DinoGame.pde from ../data/."""
    data_dir = state.DATA_DIR

    def _load(filename: str) -> pygame.Surface:
        path = data_dir / filename
        surface = pygame.image.load(str(path))
        return surface.convert_alpha()

    state.dino_run1 = _load("dinorun0000.png")
    state.dino_run2 = _load("dinorun0001.png")
    state.dino_jump = _load("dinoJump0000.png")
    state.dino_duck = _load("dinoduck0000.png")
    state.dino_duck1 = _load("dinoduck0001.png")

    state.small_cactus = _load("cactusSmall0000.png")
    state.big_cactus = _load("cactusBig0000.png")
    state.many_small_cactus = _load("cactusSmallMany0000.png")
    state.bird = _load("berd.png")
    state.bird1 = _load("berd2.png")


def reset_obstacles() -> None:
    """Reset all obstacles and world state after a generation dies."""
    state.random_addition_history = []
    state.obstacle_history = []
    state.obstacles = []
    state.birds = []
    state.obstacle_timer = 0
    state.random_addition = 0
    state.ground_counter = 0
    state.speed = 10.0


def add_obstacle() -> None:
    assert state.pop is not None
    lifespan = state.pop.population_life
    if lifespan > 1000 and random.random() < 0.15:  # 15% of the time add a bird
        temp_int = math.floor(random.random() * 3)
        state.birds.append(Bird(temp_int))
    else:  # otherwise add a cactus
        temp_int = math.floor(random.random() * 3)
        state.obstacles.append(Obstacle(temp_int))
        temp_int += 3

    state.obstacle_history.append(temp_int)
    state.random_addition = math.floor(random.random() * 50)
    state.random_addition_history.append(state.random_addition)
    state.obstacle_timer = 0


def move_obstacles() -> None:
    for obs in state.obstacles:
        obs.move(state.speed)
    state.obstacles = [obs for obs in state.obstacles if obs.pos_x >= -state.player_xpos]

    for bird in state.birds:
        bird.move(state.speed)
    state.birds = [bird for bird in state.birds if bird.pos_x >= -state.player_xpos]

    for ground in state.grounds:
        ground.move(state.speed)
    state.grounds = [ground for ground in state.grounds if ground.pos_x >= -state.player_xpos]


def show_obstacles(surface: pygame.Surface) -> None:
    for ground in state.grounds:
        ground.show(surface)
    for obs in state.obstacles:
        obs.show(surface)
    for bird in state.birds:
        bird.show(surface)


def update_obstacles(surface: pygame.Surface) -> None:
    state.obstacle_timer += 1
    state.speed += 0.002
    if state.obstacle_timer > state.minimum_time_between_obstacles + state.random_addition:
        add_obstacle()
    state.ground_counter += 1
    if state.ground_counter > 10:  # every 10 frames add a ground bit
        state.ground_counter = 0
        state.grounds.append(Ground())

    move_obstacles()
    if not state.show_nothing:
        show_obstacles(surface)


def draw_brain(surface: pygame.Surface, node_font: pygame.font.Font) -> None:
    """Show the brain of the currently displayed genome."""
    assert state.pop is not None
    start_x = 600
    start_y = 10
    w = 600
    h = 400
    if state.show_best_each_gen and state.gen_player_temp is not None:
        state.gen_player_temp.brain.draw_genome(
            surface, start_x, start_y, w, h, font=node_font
        )
    else:
        for player in state.pop.pop:
            if not player.dead:
                player.brain.draw_genome(surface, start_x, start_y, w, h, font=node_font)
                break


def write_info(
    surface: pygame.Surface,
    large_font: pygame.font.Font,
    small_font: pygame.font.Font,
) -> None:
    """Render score, generation, and neural network input/output labels."""
    assert state.pop is not None
    text_color = (200, 200, 200)

    if state.show_best_each_gen and state.gen_player_temp is not None:
        score_text = f"Score: {state.gen_player_temp.score}"
        gen_text = f"Gen: {state.gen_player_temp.gen + 1}"
    else:
        score_text = f"Score: {math.floor(state.pop.population_life / 3.0)}"
        gen_text = f"Gen: {state.pop.gen + 1}"

    score_surf = large_font.render(score_text, True, text_color)
    score_rect = score_surf.get_rect(bottomleft=(30, state.height - 30))
    surface.blit(score_surf, score_rect)

    gen_surf = large_font.render(gen_text, True, text_color)
    gen_rect = gen_surf.get_rect(bottomright=(state.width - 40, state.height - 30))
    surface.blit(gen_surf, gen_rect)

    input_labels = [
        "Distance to next obstacle",
        "Height of obstacle",
        "Width of obstacle",
        "Bird height",
        "Speed",
        "Players Y position",
        "Gap between obstacles",
        "Bias",
    ]
    x = 580
    for idx, label in enumerate(input_labels, start=1):
        y = 18 + idx * 44.44444
        surf = small_font.render(label, True, text_color)
        rect = surf.get_rect(bottomright=(x, int(y)))
        surface.blit(surf, rect)

    output_labels = [
        ("Small Jump", 118),
        ("Big Jump", 218),
        ("Duck", 318),
    ]
    for label, y in output_labels:
        surf = small_font.render(label, True, text_color)
        rect = surf.get_rect(bottomleft=(1220, y))
        surface.blit(surf, rect)


def draw_to_screen(
    surface: pygame.Surface,
    large_font: pygame.font.Font,
    small_font: pygame.font.Font,
    node_font: pygame.font.Font,
) -> None:
    if not state.show_nothing:
        surface.fill((250, 250, 250))
        ground_y = state.height - state.ground_height - 30
        pygame.draw.line(surface, (0, 0, 0), (0, ground_y), (state.width, ground_y), 2)
        draw_brain(surface, node_font)
        write_info(surface, large_font, small_font)


def handle_key_event(event: Any) -> None:
    assert state.pop is not None
    if event.unicode == "+":
        state.frame_speed += 10
        print(state.frame_speed)
    elif event.unicode == "-":
        if state.frame_speed > 10:
            state.frame_speed -= 10
            print(state.frame_speed)
    elif event.key == pygame.K_g:
        if state.pop.gen_players:
            state.show_best_each_gen = not state.show_best_each_gen
            state.up_to_gen = 0
            state.gen_player_temp = state.pop.gen_players[state.up_to_gen].clone_for_replay()
        else:
            print("No generation champions recorded yet.")
    elif event.key == pygame.K_n:
        state.show_nothing = not state.show_nothing
    elif event.key == pygame.K_RIGHT:
        if state.show_best_each_gen:
            state.up_to_gen += 1
            if state.up_to_gen >= len(state.pop.gen_players):
                state.show_best_each_gen = False
            else:
                state.gen_player_temp = state.pop.gen_players[state.up_to_gen].clone_for_replay()


def run(max_frames: int | None = None) -> None:
    """Initialize pygame and run the DinoGame NEAT loop."""
    pygame.init()
    state.width = WINDOW_WIDTH
    state.height = WINDOW_HEIGHT
    screen = pygame.display.set_mode((state.width, state.height))
    pygame.display.set_caption("Dino Game AI (NEAT)")

    clock = pygame.time.Clock()
    large_font = pygame.font.SysFont(None, 44)
    small_font = pygame.font.SysFont(None, 24)
    node_font = pygame.font.SysFont(None, 14)

    load_sprites()
    reset_obstacles()
    state.grounds = []
    state.next_connection_no = 1000
    state.pop = Population(POPULATION_SIZE)

    running = True
    frames = 0
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                handle_key_event(event)

        draw_to_screen(screen, large_font, small_font, node_font)

        if state.show_best_each_gen and state.gen_player_temp is not None:
            if not state.gen_player_temp.dead:
                state.gen_player_temp.update_local_obstacles(
                    None if state.show_nothing else screen
                )
                state.gen_player_temp.look()
                state.gen_player_temp.think()
                state.gen_player_temp.update()
                if not state.show_nothing:
                    state.gen_player_temp.show(screen)
            else:
                state.up_to_gen += 1
                if state.up_to_gen >= len(state.pop.gen_players):
                    state.up_to_gen = 0
                    state.show_best_each_gen = False
                else:
                    state.gen_player_temp = state.pop.gen_players[
                        state.up_to_gen
                    ].clone_for_replay()
        else:
            if not state.pop.done():
                update_obstacles(screen)
                state.pop.update_alive(screen)
            else:
                state.pop.natural_selection()
                reset_obstacles()

        if not state.show_nothing:
            pygame.display.flip()

        clock.tick(state.frame_speed)
        frames += 1
        if max_frames is not None and frames >= max_frames:
            running = False

    pygame.quit()


if __name__ == "__main__":
    run()
