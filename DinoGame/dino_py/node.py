from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .connection_gene import ConnectionGene


@dataclass
class Vec2:
    """Lightweight replacement for Processing's PVector."""

    x: float = 0.0
    y: float = 0.0


class Node:
    def __init__(self, no: int) -> None:
        self.number: int = no
        self.input_sum: float = 0.0  # current sum i.e. before activation
        self.output_value: float = 0.0  # after activation function is applied
        self.output_connections: list[ConnectionGene] = []
        self.layer: int = 0
        self.draw_pos: Vec2 = Vec2()

    def engage(self) -> None:
        """Send this node's output to the inputs of the nodes it is connected to."""
        if self.layer != 0:  # no sigmoid for the inputs and bias
            self.output_value = self.sigmoid(self.input_sum)

        for conn in self.output_connections:
            if conn.enabled:
                conn.to_node.input_sum += conn.weight * self.output_value

    def step_function(self, x: float) -> float:
        """Not used."""
        if x < 0:
            return 0.0
        return 1.0

    def sigmoid(self, x: float) -> float:
        """Sigmoid activation function: 1 / (1 + e^(-4.9 * x))."""
        z = -4.9 * x
        if z > 709.0:
            # Avoid OverflowError; matches Java float 1 / (1 + Infinity) == 0.0
            return 0.0
        return 1.0 / (1.0 + math.exp(z))

    def is_connected_to(self, node: Node) -> bool:
        """Return whether this node is connected to the parameter node."""
        if node.layer == self.layer:  # nodes in the same layer cannot be connected
            return False

        if node.layer < self.layer:
            for conn in node.output_connections:
                if conn.to_node is self:
                    return True
        else:
            for conn in self.output_connections:
                if conn.to_node is node:
                    return True

        return False

    def clone(self) -> Node:
        """Return a copy of this node."""
        cloned = Node(self.number)
        cloned.layer = self.layer
        return cloned
