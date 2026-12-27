from __future__ import annotations

import random
from typing import TYPE_CHECKING

from .connection_history import ConnectionHistory
from .genome import Genome

if TYPE_CHECKING:
    from .player import Player


class Species:
    def __init__(self, p: Player | None = None) -> None:
        self.players: list[Player] = []
        self.best_fitness: float = 0.0
        self.champ: Player | None = None
        self.average_fitness: float = 0.0
        self.staleness: int = 0  # generations without improvement
        self.rep: Genome | None = None

        # coefficients for testing compatibility
        self.excess_coeff: float = 1.0
        self.weight_diff_coeff: float = 0.5
        self.compatibility_threshold: float = 3.0

        # Mirrors overloaded constructor Species(Player p)
        if p is not None:
            self.players.append(p)
            self.best_fitness = p.fitness
            self.rep = p.brain.clone()
            self.champ = p.clone_for_replay()

    def same_species(self, g: Genome) -> bool:
        """Return whether the parameter genome belongs to this species."""
        assert self.rep is not None
        excess_and_disjoint = self.get_excess_disjoint(g, self.rep)
        average_weight_diff = self.average_weight_diff(g, self.rep)

        large_genome_normaliser = float(len(g.genes) - 20)
        if large_genome_normaliser < 1.0:
            large_genome_normaliser = 1.0

        compatibility = (
            self.excess_coeff * excess_and_disjoint / large_genome_normaliser
        ) + (self.weight_diff_coeff * average_weight_diff)
        return self.compatibility_threshold > compatibility

    def add_to_species(self, p: Player) -> None:
        """Add a player to this species."""
        self.players.append(p)

    def get_excess_disjoint(self, brain1: Genome, brain2: Genome) -> float:
        """Return the number of excess and disjoint genes between 2 genomes."""
        matching = 0.0
        for g1 in brain1.genes:
            for g2 in brain2.genes:
                if g1.innovation_no == g2.innovation_no:
                    matching += 1.0
                    break
        return float(len(brain1.genes) + len(brain2.genes) - 2.0 * matching)

    def average_weight_diff(self, brain1: Genome, brain2: Genome) -> float:
        """Return average weight difference between matching genes."""
        if len(brain1.genes) == 0 or len(brain2.genes) == 0:
            return 0.0

        matching = 0.0
        total_diff = 0.0
        for g1 in brain1.genes:
            for g2 in brain2.genes:
                if g1.innovation_no == g2.innovation_no:
                    matching += 1.0
                    total_diff += abs(g1.weight - g2.weight)
                    break

        if matching == 0.0:  # avoid division by 0
            return 100.0
        return total_diff / matching

    def sort_species(self) -> None:
        """Sort players in this species by fitness descending (selection sort)."""
        temp: list[Player] = []

        while self.players:
            max_fit = 0.0
            max_index = 0
            for j, player in enumerate(self.players):
                if player.fitness > max_fit:
                    max_fit = player.fitness
                    max_index = j
            temp.append(self.players.pop(max_index))

        self.players = temp.copy()
        if len(self.players) == 0:
            self.staleness = 200
            return

        if self.players[0].fitness > self.best_fitness:
            self.staleness = 0
            self.best_fitness = self.players[0].fitness
            self.rep = self.players[0].brain.clone()
            self.champ = self.players[0].clone_for_replay()
        else:
            self.staleness += 1

    def set_average(self) -> None:
        """Compute average fitness of players in this species."""
        if not self.players:
            self.average_fitness = 0.0
            return
        self.average_fitness = sum(p.fitness for p in self.players) / len(self.players)

    def give_me_baby(self, innovation_history: list[ConnectionHistory]) -> Player:
        """Produce a mutated offspring from this species."""
        if random.random() < 0.25:
            baby = self.select_player().clone()
        else:
            parent1 = self.select_player()
            parent2 = self.select_player()
            if parent1.fitness < parent2.fitness:
                baby = parent2.crossover(parent1)
            else:
                baby = parent1.crossover(parent2)

        baby.brain.mutate(innovation_history)
        return baby

    def select_player(self) -> Player:
        """Select a player based on fitness-proportionate roulette wheel."""
        fitness_sum = sum(p.fitness for p in self.players)
        rand = random.uniform(0.0, fitness_sum)
        running_sum = 0.0

        for player in self.players:
            running_sum += player.fitness
            if running_sum > rand:
                return player

        return self.players[0]

    def cull(self) -> None:
        """Kill off the bottom half of the species."""
        if len(self.players) > 2:
            del self.players[len(self.players) // 2 :]

    def fitness_sharing(self) -> None:
        """Divide each player's fitness by the species size."""
        count = len(self.players)
        if count == 0:
            return
        for player in self.players:
            player.fitness /= count
