from __future__ import annotations

import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .node import Node


class ConnectionGene:
    """A connection between 2 nodes."""

    def __init__(self, from_node: Node, to_node: Node, w: float, inno: int) -> None:
        self.from_node: Node = from_node
        self.to_node: Node = to_node
        self.weight: float = w
        self.enabled: bool = True
        self.innovation_no: int = inno

    def mutate_weight(self) -> None:
        """Mutate the connection weight."""
        rand2 = random.random()
        if rand2 < 0.1:  # 10% of the time completely change the weight
            self.weight = random.uniform(-1.0, 1.0)
        else:  # otherwise slightly change it
            self.weight += random.gauss(0.0, 1.0) / 50.0
            # keep weight between bounds
            if self.weight > 1.0:
                self.weight = 1.0
            if self.weight < -1.0:
                self.weight = -1.0

    def clone(self, from_node: Node, to_node: Node) -> ConnectionGene:
        """Return a copy of this ConnectionGene."""
        cloned = ConnectionGene(from_node, to_node, self.weight, self.innovation_no)
        cloned.enabled = self.enabled
        return cloned
