from __future__ import annotations

import math
import random
from typing import Any

from . import state
from .connection_gene import ConnectionGene
from .connection_history import ConnectionHistory
from .node import Node, Vec2


class Genome:
    def __init__(self, inputs: int, outputs: int, crossover: bool = False) -> None:
        self.genes: list[ConnectionGene] = []
        self.nodes: list[Node] = []
        self.inputs: int = inputs
        self.outputs: int = outputs
        self.layers: int = 2
        self.next_node: int = 0
        self.bias_node: int = 0
        self.network: list[Node] = []

        # Mirrors overloaded constructor Genome(int in, int out, boolean crossover)
        if crossover:
            return

        # create input nodes
        for i in range(self.inputs):
            self.nodes.append(Node(i))
            self.next_node += 1
            self.nodes[i].layer = 0

        # create output nodes
        for i in range(self.outputs):
            self.nodes.append(Node(i + self.inputs))
            self.nodes[i + self.inputs].layer = 1
            self.next_node += 1

        # bias node
        self.nodes.append(Node(self.next_node))
        self.bias_node = self.next_node
        self.next_node += 1
        self.nodes[self.bias_node].layer = 0

    def get_node(self, node_number: int) -> Node | None:
        """Return the node with a matching number."""
        for node in self.nodes:
            if node.number == node_number:
                return node
        return None

    def connect_nodes(self) -> None:
        """Add outgoing connections to each node for feedforward traversal."""
        for node in self.nodes:
            node.output_connections.clear()

        for gene in self.genes:
            gene.from_node.output_connections.append(gene)

    def feed_forward(self, input_values: list[float]) -> list[float]:
        """Feed input values into the NN and return output array."""
        for i in range(self.inputs):
            self.nodes[i].output_value = input_values[i]
        self.nodes[self.bias_node].output_value = 1.0  # output of bias is 1

        for node in self.network:
            node.engage()

        outs = [self.nodes[self.inputs + i].output_value for i in range(self.outputs)]

        for node in self.nodes:  # reset all the nodes for the next feed forward
            node.input_sum = 0.0

        return outs

    def generate_network(self) -> None:
        """Set up the NN as a list of nodes in layer order."""
        self.connect_nodes()
        self.network = []

        for l in range(self.layers):
            for node in self.nodes:
                if node.layer == l:
                    self.network.append(node)

    def add_node(self, innovation_history: list[ConnectionHistory]) -> None:
        """Mutate the NN by splitting a random connection with a new node."""
        if len(self.genes) == 0:
            self.add_connection(innovation_history)
            return

        random_connection = math.floor(random.random() * len(self.genes))

        while (
            self.genes[random_connection].from_node is self.nodes[self.bias_node]
            and len(self.genes) != 1
        ):  # don't disconnect bias
            random_connection = math.floor(random.random() * len(self.genes))

        old_gene = self.genes[random_connection]
        old_gene.enabled = False

        new_node_no = self.next_node
        self.nodes.append(Node(new_node_no))
        self.next_node += 1
        new_node = self.get_node(new_node_no)
        assert new_node is not None

        # add a new connection to the new node with a weight of 1
        connection_innovation_number = self.get_innovation_number(
            innovation_history, old_gene.from_node, new_node
        )
        self.genes.append(
            ConnectionGene(old_gene.from_node, new_node, 1.0, connection_innovation_number)
        )

        # add a new connection from the new node with the same weight as the disabled connection
        connection_innovation_number = self.get_innovation_number(
            innovation_history, new_node, old_gene.to_node
        )
        self.genes.append(
            ConnectionGene(
                new_node, old_gene.to_node, old_gene.weight, connection_innovation_number
            )
        )
        new_node.layer = old_gene.from_node.layer + 1

        # connect the bias to the new node with a weight of 0
        connection_innovation_number = self.get_innovation_number(
            innovation_history, self.nodes[self.bias_node], new_node
        )
        self.genes.append(
            ConnectionGene(
                self.nodes[self.bias_node], new_node, 0.0, connection_innovation_number
            )
        )

        # if the new node's layer equals the output node's layer, shift layers >= new_node.layer up
        if new_node.layer == old_gene.to_node.layer:
            for i in range(len(self.nodes) - 1):  # don't include this newest node
                if self.nodes[i].layer >= new_node.layer:
                    self.nodes[i].layer += 1
            self.layers += 1

        self.connect_nodes()

    def add_connection(self, innovation_history: list[ConnectionHistory]) -> None:
        """Add a connection between 2 nodes which aren't currently connected."""
        if self.fully_connected():
            print("connection failed")
            return

        random_node1 = math.floor(random.random() * len(self.nodes))
        random_node2 = math.floor(random.random() * len(self.nodes))
        while self.random_connection_nodes_are_invalid(random_node1, random_node2):
            random_node1 = math.floor(random.random() * len(self.nodes))
            random_node2 = math.floor(random.random() * len(self.nodes))

        if self.nodes[random_node1].layer > self.nodes[random_node2].layer:
            random_node1, random_node2 = random_node2, random_node1

        connection_innovation_number = self.get_innovation_number(
            innovation_history, self.nodes[random_node1], self.nodes[random_node2]
        )

        self.genes.append(
            ConnectionGene(
                self.nodes[random_node1],
                self.nodes[random_node2],
                random.uniform(-1.0, 1.0),
                connection_innovation_number,
            )
        )
        self.connect_nodes()

    def random_connection_nodes_are_invalid(self, r1: int, r2: int) -> bool:
        """Check whether two node indices cannot form a new connection."""
        if self.nodes[r1].layer == self.nodes[r2].layer:
            return True
        if self.nodes[r1].is_connected_to(self.nodes[r2]):
            return True
        return False

    def get_innovation_number(
        self,
        innovation_history: list[ConnectionHistory],
        from_node: Node,
        to_node: Node,
    ) -> int:
        """Return existing innovation number for a matching mutation, or assign a new one."""
        is_new = True
        connection_innovation_number = state.next_connection_no

        for hist in innovation_history:
            if hist.matches(self, from_node, to_node):
                is_new = False
                connection_innovation_number = hist.innovation_number
                break

        if is_new:
            inno_numbers = [gene.innovation_no for gene in self.genes]
            innovation_history.append(
                ConnectionHistory(
                    from_node.number,
                    to_node.number,
                    connection_innovation_number,
                    inno_numbers,
                )
            )
            state.next_connection_no += 1

        return connection_innovation_number

    def fully_connected(self) -> bool:
        """Return whether the network is fully connected."""
        max_connections = 0
        nodes_in_layers = [0] * self.layers

        for node in self.nodes:
            nodes_in_layers[node.layer] += 1

        for i in range(self.layers - 1):
            nodes_in_front = 0
            for j in range(i + 1, self.layers):
                nodes_in_front += nodes_in_layers[j]
            max_connections += nodes_in_layers[i] * nodes_in_front

        return max_connections == len(self.genes)

    def mutate(self, innovation_history: list[ConnectionHistory]) -> None:
        """Mutate the genome weights, connections, and nodes."""
        if len(self.genes) == 0:
            self.add_connection(innovation_history)

        rand1 = random.random()
        if rand1 < 0.8:  # 80% of the time mutate weights
            for gene in self.genes:
                gene.mutate_weight()

        # Note: original code checks < 0.08 (comment says 5%)
        rand2 = random.random()
        if rand2 < 0.08:
            self.add_connection(innovation_history)

        # Note: original code checks < 0.02 (comment says 1%)
        rand3 = random.random()
        if rand3 < 0.02:
            self.add_node(innovation_history)

    def crossover(self, parent2: Genome) -> Genome:
        """Called when this Genome is fitter than parent2."""
        child = Genome(self.inputs, self.outputs, crossover=True)
        child.genes.clear()
        child.nodes.clear()
        child.layers = self.layers
        child.next_node = self.next_node
        child.bias_node = self.bias_node

        child_genes: list[ConnectionGene] = []
        is_enabled: list[bool] = []

        for gene in self.genes:
            set_enabled = True
            parent2_gene_idx = self.matching_gene(parent2, gene.innovation_no)
            if parent2_gene_idx != -1:
                parent2_gene = parent2.genes[parent2_gene_idx]
                if not gene.enabled or not parent2_gene.enabled:
                    if random.random() < 0.75:  # 75% chance to disable child's gene
                        set_enabled = False
                if random.random() < 0.5:
                    child_genes.append(gene)
                else:
                    child_genes.append(parent2_gene)
            else:  # disjoint or excess gene
                child_genes.append(gene)
                set_enabled = gene.enabled
            is_enabled.append(set_enabled)

        for node in self.nodes:
            child.nodes.append(node.clone())

        for i, cgene in enumerate(child_genes):
            from_node = child.get_node(cgene.from_node.number)
            to_node = child.get_node(cgene.to_node.number)
            assert from_node is not None and to_node is not None
            cloned_gene = cgene.clone(from_node, to_node)
            cloned_gene.enabled = is_enabled[i]
            child.genes.append(cloned_gene)

        child.connect_nodes()
        return child

    def matching_gene(self, parent2: Genome, innovation_number: int) -> int:
        """Return index of gene matching innovation_number in parent2, or -1."""
        for i, gene in enumerate(parent2.genes):
            if gene.innovation_no == innovation_number:
                return i
        return -1

    def print_genome(self) -> None:
        """Print info about the genome to the console."""
        print("Print genome  layers:", self.layers)
        print("bias node:", self.bias_node)
        print("nodes")
        print(",".join(str(node.number) for node in self.nodes) + ",")
        print("Genes")
        for gene in self.genes:
            print(
                f"gene {gene.innovation_no}",
                f"From node {gene.from_node.number}",
                f"To node {gene.to_node.number}",
                f"is enabled {gene.enabled}",
                f"from layer {gene.from_node.layer}",
                f"to layer {gene.to_node.layer}",
                f"weight: {gene.weight}",
            )
        print()

    def clone(self) -> Genome:
        """Return a deep-enough copy of this genome with re-linked node references."""
        cloned = Genome(self.inputs, self.outputs, crossover=True)

        for node in self.nodes:
            cloned.nodes.append(node.clone())

        for gene in self.genes:
            from_node = cloned.get_node(gene.from_node.number)
            to_node = cloned.get_node(gene.to_node.number)
            assert from_node is not None and to_node is not None
            cloned.genes.append(gene.clone(from_node, to_node))

        cloned.layers = self.layers
        cloned.next_node = self.next_node
        cloned.bias_node = self.bias_node
        cloned.connect_nodes()
        return cloned

    def draw_genome(
        self,
        surface: Any,
        start_x: int,
        start_y: int,
        w: int,
        h: int,
        font: Any = None,
    ) -> None:
        """Draw the genome network on a pygame surface."""
        import pygame

        all_nodes: list[list[Node]] = []
        node_poses: list[Vec2] = []
        node_numbers: list[int] = []

        for i in range(self.layers):
            layer_nodes = [node for node in self.nodes if node.layer == i]
            all_nodes.append(layer_nodes)

        denom = float(self.layers - 1) if self.layers > 1 else 1.0
        for i in range(self.layers):
            x = start_x + (float(i) * w) / denom
            layer_size = len(all_nodes[i])
            for j, node in enumerate(all_nodes[i]):
                y = start_y + ((float(j) + 1.0) * h) / (float(layer_size) + 1.0)
                node_poses.append(Vec2(x, y))
                node_numbers.append(node.number)

        # draw connections (matches Genome.pde where final color is based on weight sign)
        for gene in self.genes:
            from_pos = node_poses[node_numbers.index(gene.from_node.number)]
            to_pos = node_poses[node_numbers.index(gene.to_node.number)]
            color = (255, 0, 0) if gene.weight > 0 else (0, 0, 255)
            line_width = max(1, round(abs(gene.weight) * 5.0))
            pygame.draw.line(
                surface,
                color,
                (int(from_pos.x), int(from_pos.y)),
                (int(to_pos.x), int(to_pos.y)),
                line_width,
            )

        # draw nodes on top of connections
        for pos, num in zip(node_poses, node_numbers):
            cx, cy = int(pos.x), int(pos.y)
            pygame.draw.circle(surface, (255, 255, 255), (cx, cy), 10)
            pygame.draw.circle(surface, (0, 0, 0), (cx, cy), 10, 1)
            if font is not None:
                label = font.render(str(num), True, (0, 0, 0))
                rect = label.get_rect(center=(cx, cy))
                surface.blit(label, rect)
