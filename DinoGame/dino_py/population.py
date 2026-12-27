from __future__ import annotations

import math
from typing import Any

from . import state
from .connection_history import ConnectionHistory
from .player import Player
from .species import Species


class Population:
    def __init__(self, size: int) -> None:
        self.pop: list[Player] = []
        self.best_player: Player | None = None
        self.best_score: int = 0
        self.gen: int = 0
        self.innovation_history: list[ConnectionHistory] = []
        self.gen_players: list[Player] = []
        self.species: list[Species] = []

        self.mass_extinction_event: bool = False
        self.new_stage: bool = False
        self.population_life: int = 0

        for i in range(size):
            self.pop.append(Player())
            self.pop[i].brain.generate_network()
            self.pop[i].brain.mutate(self.innovation_history)

    def update_alive(self, surface: Any = None) -> None:
        """Update and optionally draw all alive players."""
        self.population_life += 1
        for player in self.pop:
            if not player.dead:
                player.look()
                player.think()
                player.update()
                if not state.show_nothing and surface is not None:
                    player.show(surface)

    def done(self) -> bool:
        """Return True if all players are dead."""
        return all(player.dead for player in self.pop)

    def set_best_player(self) -> None:
        """Update global best player and generation history."""
        if not self.species or not self.species[0].players:
            return
        temp_best = self.species[0].players[0]
        temp_best.gen = self.gen

        if temp_best.score > self.best_score:
            self.gen_players.append(temp_best.clone_for_replay())
            print("old best:", self.best_score)
            print("new best:", temp_best.score)
            self.best_score = temp_best.score
            self.best_player = temp_best.clone_for_replay()

    def natural_selection(self) -> None:
        """Separate into species, cull, reproduce, and advance generation."""
        self.speciate()
        self.calculate_fitness()
        self.sort_species()
        if self.mass_extinction_event:
            self.mass_extinction()
            self.mass_extinction_event = False
        self.cull_species()
        self.set_best_player()
        self.kill_stale_species()
        self.kill_bad_species()

        print(
            "generation",
            self.gen,
            "Number of mutations",
            len(self.innovation_history),
            f"species: {len(self.species)}",
            "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
        )

        average_sum = self.get_avg_fitness_sum()
        children: list[Player] = []
        print("Species:")
        for sp in self.species:
            print("best unadjusted fitness:", sp.best_fitness)
            parts = [
                f"player {i} fitness: {p.fitness} score {p.score}"
                for i, p in enumerate(sp.players)
            ]
            print(" ".join(parts))
            assert sp.champ is not None
            children.append(sp.champ.clone())

            if average_sum == 0.0:
                no_of_children = 0
            else:
                no_of_children = math.floor(sp.average_fitness / average_sum * len(self.pop)) - 1
            for _ in range(no_of_children):
                children.append(sp.give_me_baby(self.innovation_history))

        while len(children) < len(self.pop):
            children.append(self.species[0].give_me_baby(self.innovation_history))

        self.pop.clear()
        self.pop = children.copy()
        self.gen += 1
        for player in self.pop:
            player.brain.generate_network()

        self.population_life = 0

    def speciate(self) -> None:
        """Separate population into species based on compatibility with previous leaders."""
        for sp in self.species:
            sp.players.clear()

        for player in self.pop:
            species_found = False
            for sp in self.species:
                if sp.same_species(player.brain):
                    sp.add_to_species(player)
                    species_found = True
                    break
            if not species_found:
                self.species.append(Species(player))

    def calculate_fitness(self) -> None:
        """Calculate fitness of players (starts at index 1 to match original Population.pde)."""
        for i in range(1, len(self.pop)):
            self.pop[i].calculate_fitness()

    def sort_species(self) -> None:
        """Sort players within each species and species by bestFitness descending."""
        for sp in self.species:
            sp.sort_species()

        temp: list[Species] = []
        while self.species:
            max_fit = 0.0
            max_index = 0
            for j, sp in enumerate(self.species):
                if sp.best_fitness > max_fit:
                    max_fit = sp.best_fitness
                    max_index = j
            temp.append(self.species.pop(max_index))
        self.species = temp.copy()

    def kill_stale_species(self) -> None:
        """Remove species that haven't improved in 15 generations (keep top 2)."""
        i = 2
        while i < len(self.species):
            if self.species[i].staleness >= 15:
                self.species.pop(i)
            else:
                i += 1

    def kill_bad_species(self) -> None:
        """Kill species allocated fewer than 1 child (keep top 1)."""
        average_sum = self.get_avg_fitness_sum()
        if average_sum == 0.0:
            # Matches Java float 0/0 = NaN where (NaN < 1) is false
            return

        i = 1
        while i < len(self.species):
            if self.species[i].average_fitness / average_sum * len(self.pop) < 1:
                self.species.pop(i)
            else:
                i += 1

    def get_avg_fitness_sum(self) -> float:
        return sum(sp.average_fitness for sp in self.species)

    def cull_species(self) -> None:
        for sp in self.species:
            sp.cull()
            sp.fitness_sharing()
            sp.set_average()

    def mass_extinction(self) -> None:
        i = 5
        while i < len(self.species):
            self.species.pop(i)
