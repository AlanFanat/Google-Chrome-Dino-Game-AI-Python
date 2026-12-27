from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .genome import Genome
    from .node import Node


class ConnectionHistory:
    def __init__(
        self,
        from_node: int,
        to_node: int,
        inno: int,
        innovation_nos: list[int],
    ) -> None:
        self.from_node: int = from_node
        self.to_node: int = to_node
        self.innovation_number: int = inno
        # Shallow copy matching Java's (ArrayList)innovationNos.clone()
        self.innovation_numbers: list[int] = innovation_nos.copy()

    def matches(self, genome: Genome, from_node: Node, to_node: Node) -> bool:
        """Return whether the genome matches the original genome and connection nodes."""
        if len(genome.genes) == len(self.innovation_numbers):
            if from_node.number == self.from_node and to_node.number == self.to_node:
                for gene in genome.genes:
                    if gene.innovation_no not in self.innovation_numbers:
                        return False
                return True
        return False
