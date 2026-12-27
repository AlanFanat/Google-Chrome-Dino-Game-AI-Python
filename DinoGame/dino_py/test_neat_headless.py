"""Headless verification for Stage 1 (NEAT core) without opening any window."""

from __future__ import annotations

import random
import sys
from pathlib import Path

# Allow running both as `python dino_py/test_neat_headless.py` and `python -m dino_py.test_neat_headless`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dino_py import state
from dino_py.connection_history import ConnectionHistory
from dino_py.genome import Genome
from dino_py.species import Species


def main() -> None:
    random.seed(42)
    state.next_connection_no = 1000

    pop_size = 500
    innovation_history: list[ConnectionHistory] = []
    genomes: list[Genome] = []

    for _ in range(pop_size):
        g = Genome(7, 3)
        g.generate_network()
        g.mutate(innovation_history)
        g.generate_network()
        genomes.append(g)

    assert len(genomes) == pop_size
    assert len(innovation_history) > 0

    # Verify one feedforward step on every genome
    sample_inputs = [0.1, 80.0, 40.0, 0.0, 10.0, 0.0, 0.0]
    outputs_list = []
    for g in genomes:
        outs = g.feed_forward(sample_inputs)
        assert len(outs) == 3, f"Expected 3 outputs, got {len(outs)}"
        assert all(0.0 <= v <= 1.0 for v in outs), f"Sigmoid output out of [0,1]: {outs}"
        assert all(n.input_sum == 0.0 for n in g.nodes), "input_sum was not reset"
        outputs_list.append(outs)

    # Verify add_node, clone, crossover, and Species compatibility math
    g0 = genomes[0]
    g0.add_node(innovation_history)
    g0.generate_network()
    outs_after_node = g0.feed_forward(sample_inputs)
    assert len(outs_after_node) == 3
    assert g0.layers >= 3

    g0_clone = g0.clone()
    g0_clone.generate_network()
    assert g0_clone.feed_forward(sample_inputs) == outs_after_node
    assert g0_clone.nodes is not g0.nodes
    assert all(
        c1 is not c2 for c1, c2 in zip(g0.genes, g0_clone.genes)
    )

    child = g0.crossover(genomes[1])
    child.generate_network()
    child_outs = child.feed_forward(sample_inputs)
    assert len(child_outs) == 3

    # Minimal Species check using rep directly
    sp = Species()
    sp.rep = g0.clone()
    assert sp.same_species(g0_clone) is True
    assert sp.average_weight_diff(g0, g0_clone) == 0.0
    assert sp.get_excess_disjoint(g0, g0_clone) == 0.0

    # Verify sigmoid overflow guard matches Java float behavior
    assert g0.nodes[0].sigmoid(-10000.0) == 0.0
    assert g0.nodes[0].sigmoid(10000.0) == 1.0

    # Check pygame was NOT imported during Stage 1
    assert "pygame" not in sys.modules

    print(
        f"Stage 1 PASS: pop={pop_size}, innovations={len(innovation_history)}, "
        f"next_connection_no={state.next_connection_no}, "
        f"sample_out[0]={[round(v, 4) for v in outputs_list[0]]}, "
        f"g0_layers={g0.layers}, child_genes={len(child.genes)}"
    )


if __name__ == "__main__":
    main()
