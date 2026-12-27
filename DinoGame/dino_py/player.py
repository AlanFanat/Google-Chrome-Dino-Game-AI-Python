from __future__ import annotations

from typing import Any

from . import state
from .bird import Bird
from .genome import Genome
from .ground import Ground
from .obstacle import Obstacle


class Player:
    def __init__(self) -> None:
        self.fitness: float = 0.0
        self.replay: bool = False

        self.unadjusted_fitness: float = 0.0
        self.lifespan: int = 0
        self.best_score: int = 0
        self.dead: bool = False
        self.score: int = 0
        self.gen: int = 0

        self.genome_inputs: int = 7
        self.genome_outputs: int = 3
        self.brain: Genome = Genome(self.genome_inputs, self.genome_outputs)

        self.vision: list[float] = [0.0] * self.genome_inputs
        self.decision: list[float] = [0.0] * self.genome_outputs

        self.pos_y: float = 0.0
        self.vel_y: float = 0.0
        self.gravity: float = 1.2
        self.run_count: int = -5
        self.size: int = 20

        self.replay_obstacles: list[Obstacle] = []
        self.replay_birds: list[Bird] = []
        self.local_obstacle_history: list[int] = []
        self.local_random_addition_history: list[int] = []
        self.history_counter: int = 0
        self.local_obstacle_timer: int = 0
        self.local_speed: float = 10.0
        self.local_random_addition: int = 0

        self.duck: bool = False

    def show(self, surface: Any) -> None:
        """Draw the dino sprite according to its current animation state."""
        if self.duck and self.pos_y == 0:
            sprite = state.dino_duck if self.run_count < 0 else state.dino_duck1
        elif self.pos_y == 0:
            sprite = state.dino_run1 if self.run_count < 0 else state.dino_run2
        else:
            sprite = state.dino_jump

        x = state.player_xpos - sprite.get_width() / 2
        y = state.height - state.ground_height - (self.pos_y + sprite.get_height())
        surface.blit(sprite, (int(x), int(y)))

        self.run_count += 1
        if self.run_count > 5:
            self.run_count = -5

    def increment_counters(self) -> None:
        self.lifespan += 1
        if self.lifespan % 3 == 0:
            self.score += 1

    def move(self) -> None:
        """Update vertical physics and check collisions."""
        self.pos_y += self.vel_y
        if self.pos_y > 0:
            self.vel_y -= self.gravity
        else:
            self.vel_y = 0.0
            self.pos_y = 0.0

        run_w = state.dino_run1.get_width()
        run_h = state.dino_run1.get_height()
        duck_w = state.dino_duck.get_width()
        duck_h = state.dino_duck.get_height()

        obstacles = self.replay_obstacles if self.replay else state.obstacles
        birds = self.replay_birds if self.replay else state.birds

        for obs in obstacles:
            if obs.collided(state.player_xpos, self.pos_y + run_h / 2, run_w * 0.5, run_h):
                self.dead = True

        for bird in birds:
            if self.duck and self.pos_y == 0:
                if bird.collided(
                    state.player_xpos, self.pos_y + duck_h / 2, duck_w * 0.8, duck_h
                ):
                    self.dead = True
            else:
                if bird.collided(
                    state.player_xpos, self.pos_y + run_h / 2, run_w * 0.5, run_h
                ):
                    self.dead = True

    def jump(self, big_jump: bool) -> None:
        if self.pos_y == 0:
            if big_jump:
                self.gravity = 1.0
                self.vel_y = 20.0
            else:
                self.gravity = 1.2
                self.vel_y = 16.0

    def ducking(self, is_ducking: bool) -> None:
        if self.pos_y != 0 and is_ducking:
            self.gravity = 3.0
        self.duck = is_ducking

    def update(self) -> None:
        self.increment_counters()
        self.move()

    def look(self) -> None:
        """Compute the 7 input features for the neural network."""
        obstacles = self.replay_obstacles if self.replay else state.obstacles
        birds = self.replay_birds if self.replay else state.birds
        current_speed = self.local_speed if self.replay else state.speed
        dino_left = state.player_xpos - state.dino_run1.get_width() / 2

        min_dist = 10000.0
        min_index = -1
        is_bird = False

        for i, obs in enumerate(obstacles):
            dist = obs.pos_x + obs.w / 2 - dino_left
            if 0 < dist < min_dist:
                min_dist = dist
                min_index = i

        for i, bird in enumerate(birds):
            dist = bird.pos_x + bird.w / 2 - dino_left
            if 0 < dist < min_dist:
                min_dist = dist
                min_index = i
                is_bird = True

        self.vision[4] = current_speed
        self.vision[5] = self.pos_y

        if min_index == -1:
            self.vision[0] = 0.0
            self.vision[1] = 0.0
            self.vision[2] = 0.0
            self.vision[3] = 0.0
            self.vision[6] = 0.0
        else:
            self.vision[0] = 1.0 / (min_dist / 10.0)
            if is_bird:
                closest_bird = birds[min_index]
                self.vision[1] = closest_bird.h
                self.vision[2] = closest_bird.w
                self.vision[3] = 0.0 if closest_bird.type_of_bird == 0 else closest_bird.pos_y
            else:
                closest_obs = obstacles[min_index]
                self.vision[1] = float(closest_obs.h)
                self.vision[2] = float(closest_obs.w)
                self.vision[3] = 0.0

            # vision[6] is the inverse gap between the closest obstacle and the next one
            best_index = min_index
            closest_dist = min_dist
            min_dist = 10000.0
            min_index = -1

            for i, obs in enumerate(obstacles):
                if is_bird or i != best_index:
                    dist = obs.pos_x + obs.w / 2 - dino_left
                    if 0 < dist < min_dist:
                        min_dist = dist
                        min_index = i

            for i, bird in enumerate(birds):
                if (not is_bird) or i != best_index:
                    dist = bird.pos_x + bird.w / 2 - dino_left
                    if 0 < dist < min_dist:
                        min_dist = dist
                        min_index = i

            if min_index == -1:
                self.vision[6] = 0.0
            else:
                gap = min_dist - closest_dist
                self.vision[6] = 0.0 if gap == 0 else 1.0 / gap

    def think(self) -> None:
        """Feed vision through the brain and convert outputs into an action."""
        max_val = 0.0
        max_index = 0
        self.decision = self.brain.feed_forward(self.vision)

        for i, val in enumerate(self.decision):
            if val > max_val:
                max_val = val
                max_index = i

        if max_val < 0.7:
            self.ducking(False)
            return

        if max_index == 0:
            self.jump(False)
        elif max_index == 1:
            self.jump(True)
        elif max_index == 2:
            self.ducking(True)

    def clone(self) -> Player:
        cloned = Player()
        cloned.brain = self.brain.clone()
        cloned.fitness = self.fitness
        cloned.brain.generate_network()
        cloned.gen = self.gen
        cloned.best_score = self.score
        return cloned

    def clone_for_replay(self) -> Player:
        cloned = Player()
        cloned.brain = self.brain.clone()
        cloned.fitness = self.fitness
        cloned.brain.generate_network()
        cloned.gen = self.gen
        cloned.best_score = self.score
        cloned.replay = True
        if self.replay:
            cloned.local_obstacle_history = self.local_obstacle_history.copy()
            cloned.local_random_addition_history = self.local_random_addition_history.copy()
        else:
            cloned.local_obstacle_history = state.obstacle_history.copy()
            cloned.local_random_addition_history = state.random_addition_history.copy()
        return cloned

    def calculate_fitness(self) -> None:
        self.fitness = float(self.score * self.score)

    def crossover(self, parent2: Player) -> Player:
        child = Player()
        child.brain = self.brain.crossover(parent2.brain)
        child.brain.generate_network()
        return child

    def update_local_obstacles(self, surface: Any = None) -> None:
        self.local_obstacle_timer += 1
        self.local_speed += 0.002
        if self.local_obstacle_timer > state.minimum_time_between_obstacles + self.local_random_addition:
            self.add_local_obstacle()
        state.ground_counter += 1
        if state.ground_counter > 10:
            state.ground_counter = 0
            state.grounds.append(Ground())

        self.move_local_obstacles()
        if surface is not None:
            self.show_local_obstacles(surface)

    def move_local_obstacles(self) -> None:
        for obs in self.replay_obstacles:
            obs.move(self.local_speed)
        self.replay_obstacles = [obs for obs in self.replay_obstacles if obs.pos_x >= -100]

        for bird in self.replay_birds:
            bird.move(self.local_speed)
        self.replay_birds = [bird for bird in self.replay_birds if bird.pos_x >= -100]

        for ground in state.grounds:
            ground.move(self.local_speed)
        state.grounds = [ground for ground in state.grounds if ground.pos_x >= -100]

    def add_local_obstacle(self) -> None:
        if self.history_counter >= len(self.local_obstacle_history):
            return
        temp_int = self.local_obstacle_history[self.history_counter]
        self.local_random_addition = self.local_random_addition_history[self.history_counter]
        self.history_counter += 1
        if temp_int < 3:
            self.replay_birds.append(Bird(temp_int))
        else:
            self.replay_obstacles.append(Obstacle(temp_int - 3))
        self.local_obstacle_timer = 0

    def show_local_obstacles(self, surface: Any) -> None:
        for ground in state.grounds:
            ground.show(surface)
        for obs in self.replay_obstacles:
            obs.show(surface)
        for bird in self.replay_birds:
            bird.show(surface)
