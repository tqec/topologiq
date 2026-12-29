"""Utilities to assist core ZX transformations.

Usage:
    Call any function/class from a separate script.

"""

import math
import random
from fractions import Fraction

import networkx as nx

from topologiq.core.blocks import ZXBlockRegistry
from topologiq.input.zx_manager import AugmentedZXGraph


#############################
# MAX EDGE ENFORCER MANAGER #
#############################
def max_edge_enforce(
    base_graph: nx.Graph,
    block_registry: ZXBlockRegistry,
    aug_zx: AugmentedZXGraph,
    types: dict[int, str],
) -> dict[int, list[int]]:
    """Ensure nodes in graph have max 4 neighbours (randomised breakup strategy).

    Args:
        base_graph: A NX version of the input ZX graph.
        block_registry: The block registry being used in upstream.
        aug_zx: The `AugmentedZXGraph` holding the primary input ZX graph.
        types: The types of all spiders in `base_graph`.

    """
    # Initialise twin tracker
    new_twin_ids = {}

    # ID S-gates w. degree > 3 or spiders w. degree > 4 or
    s_gates_more_than_three = [
        k for k, v in aug_zx.phases.items() if (v == Fraction(1, 2) and aug_zx.degrees[k] > 3)
    ]
    spiders_more_than_four = [k for k, v in aug_zx.degrees.items() if v > 4]

    # If either happens
    if s_gates_more_than_three or spiders_more_than_four:
        # Special method for single spider graphs
        non_boundary_spiders = [k for k, v in types.items() if v != "O"]
        if len(non_boundary_spiders) == 1:
            new_twin_ids = max_four_edges_single_spider_graph(base_graph, block_registry, aug_zx)

        # Generic method for all other graphs
        else:
            new_twin_ids = max_four_edges_random(
                base_graph,
                block_registry,
                aug_zx,
                s_gates_more_than_three=s_gates_more_than_three,
            )

    return new_twin_ids


######################
# MAX EDGE RE-WRITES #
######################
def max_four_edges_random(
    base_graph: nx.Graph,
    block_registry: ZXBlockRegistry,
    aug_zx: AugmentedZXGraph,
    s_gates_more_than_three: list[int] | None = None,
) -> dict[int, list[int]]:
    """Ensure nodes in graph have max 4 neighbours (randomised breakup strategy).

    Args:
        base_graph: A NX version of the input ZX graph.
        block_registry: The block registry being used in upstream.
        aug_zx: The `AugmentedZXGraph` holding the primary input ZX graph.
        s_gates_more_than_three (optional): A list of IDs of S-gates with degree > 3.

    """

    # Determine max degree
    max_id = max(aug_zx.ids)
    twin_ids = {}

    # Loop over max nodes and break as appropriate
    i = 0
    while i < 100:
        # Update list of high degree nodes on each iteration
        spiders_over_threshold = [
            n
            for n in base_graph.nodes()
            if base_graph.degree(n) > (3 if n in s_gates_more_than_three else 4)
        ]

        # Exit loop when no nodes with more than 4 edges
        if not spiders_over_threshold:
            break

        node_to_sanitise = random.choice(spiders_over_threshold)
        original_node_type = base_graph.nodes[node_to_sanitise]["zx_block"].zx_type

        # Add a twin > ID
        max_id += 1
        twin_n_id = max_id
        if node_to_sanitise in twin_ids:
            twin_ids[node_to_sanitise] = [twin_n_id]
        else:
            twin_ids[node_to_sanitise].append(twin_n_id)

        # Add a twin > node/spider
        base_graph.add_node(
            twin_n_id,
            zx_block=block_registry.get_create(zx_type=original_node_type),
            original=False,
        )

        # Add a twin > edge
        base_graph.add_edge(node_to_sanitise, twin_n_id, e_type="SIMPLE", faux=False)

        # Distribute neighbours of original spider across twins
        neighs = [n for n in list(base_graph.neighbors(node_to_sanitise)) if n != twin_n_id]
        degree_to_shuffle = base_graph.degree(node_to_sanitise) // 2
        random.shuffle(neighs)

        shuffle_c = 0
        for neigh in neighs:
            if shuffle_c >= degree_to_shuffle or base_graph.degree(node_to_sanitise) <= (
                3 if node_to_sanitise in s_gates_more_than_three else 4
            ):
                break
            if base_graph.has_edge(node_to_sanitise, neigh) and not base_graph.has_edge(
                twin_n_id, neigh
            ):
                edge_data = base_graph.get_edge_data(node_to_sanitise, neigh)
                e_type = edge_data.get("e_type", None)
                base_graph.add_edge(twin_n_id, neigh, e_type=e_type, faux=False)
                base_graph.remove_edge(node_to_sanitise, neigh)
                shuffle_c += 1

    return twin_ids


def max_four_edges_single_spider_graph(
    base_graph: nx.Graph, block_registry: ZXBlockRegistry, aug_zx: AugmentedZXGraph
) -> dict[int, list[int]]:
    """Ensure max allowed degree per node/spider.

    Args:
        base_graph: A NX version of the input ZX graph.
        block_registry: The block registry being used in upstream.
        aug_zx: The `AugmentedZXGraph` holding the primary input ZX graph.

    """

    # Split spiders into colour and boundary spiders
    spiders, boundaries = ([], [])
    [
        boundaries.append((k, v)) if v == "O" else spiders.append((k, v))
        for k, v in aug_zx.types.items()
    ]

    # Reject if graph has more than one colour spider
    if len(spiders) > 1:
        raise ValueError("Graph tagged as single spider graph is NOT single spider graph.")

    # Extract central spider info
    central_spider_id, central_spider_zx_type = spiders[0]
    twin_ids = {central_spider_id: []}

    # Remove original edges
    base_graph.remove_edges_from([(u, v) for u, v in aug_zx.e_types.keys()])

    # Calculate optimal number of spiders for graph
    n_spiders_required = max(1, math.ceil(2 + (len(boundaries) - 6) / 2))

    # ID trackers
    color_spider_ids = [central_spider_id]

    # Break single central spider into an optimal number of central spiders
    curr_id = central_spider_id
    for i in range(n_spiders_required - 1):
        # Define next ID and track it
        nxt_id = max(list(base_graph.nodes())) + 1
        twin_ids[central_spider_id].append(nxt_id)

        # Add node/spider to NX graph
        base_graph.add_node(
            nxt_id,
            zx_block=block_registry.get_create(zx_type=central_spider_zx_type),
            original=False,
        )

        # Add edge between previous and new spider
        base_graph.add_edge(curr_id, nxt_id, e_type="SIMPLE", faux=False)

        # Update ID trackers
        color_spider_ids.append(nxt_id)
        curr_id = nxt_id

    # Re-introduce boundaries into NX graph
    for boundary_id, _ in boundaries:
        # Pick an available colour spider
        current_color_spider_id = color_spider_ids[0]

        # Add edge from selected colour spider to current boundary
        assign_zx_type = aug_zx.e_types[(central_spider_id, boundary_id)]
        base_graph.add_edge(current_color_spider_id, boundary_id, e_type=assign_zx_type, faux=False)

        # Remove colour ID from available color spiders
        if base_graph.degree(current_color_spider_id) == 4:
            color_spider_ids.remove(current_color_spider_id)

    return twin_ids


##########################
# S- AND T-GATE PATTERNS #
##########################
def handle_s_spider(
    base_graph: nx.Graph,
    block_registry: ZXBlockRegistry,
    spider_id: int,
    phases: dict[int, int | Fraction],
    qubits: dict[int, int],
    rows: dict[int, int],
    s_pats: dict[int, list[tuple[int, int]]],
    y_blocks: dict[int, int],
):
    """Transform a spider with pi/2 phase into a S-pattern.

    Args:
        base_graph: A NX version of the input ZX graph.
        block_registry: The block registry being used in upstream.
        spider_id: The ID of the spider with pi/4 phase in the input graph.
        phases: The phases of spiders in the input graph.
        qubits: A dictionary with the qubit number for each spider in the graph.
        rows: A dictionary with the row number for each spider in the graph.
        s_pats: A dictionary with the lattice surgery patterns for previously-processed S-gates.
        y_blocks: A dictionary linking the original pi/2 spider in the input graph with the Y-cube in the base graph.

    """

    # Calculate next ID
    y_id = max(base_graph.nodes()) + 1

    # Remove phase of original node as it will get a pattern instead
    phases[spider_id] = 0

    # Initialisation Y-cube
    if base_graph.degree(spider_id) == 1:
        # Log and change ZX block in node attributes
        y_blocks[spider_id] = spider_id
        base_graph.nodes[spider_id]["zx_block"] = block_registry.get_create(zx_type="Y")

    # Mid-circuit S-gate
    else:
        # Log Y-cube as measurement
        y_blocks[spider_id] = y_id

        # Log S-pattern
        s_pats[y_id] = [(spider_id, y_id)]

        # Add Y-cube to base_graph
        base_graph.add_node(y_id, zx_block=block_registry.get_create(zx_type="Y"), original=False)

        # Add corresponding entry to qubit and row trackers
        qubits[y_id] = qubits[spider_id] - 1
        rows[y_id] = rows[spider_id] - 1

        # Add corresponding edge
        base_graph.add_edge(spider_id, y_id, e_type="SIMPLE", faux=False)


def handle_t_spider(
    base_graph: nx.Graph,
    block_registry: ZXBlockRegistry,
    spider_id: int,
    phases: dict[int, int | Fraction],
    qubits: dict[int, int],
    rows: dict[int, int],
    inputs: list[int],
    t_pats: dict[int, list[tuple[int, int] | None]],
    msc_blocks: dict[int, int],
    conditionals: dict[int, int],
    ante: dict[int, set[int]],
):
    """Transform a spider with pi/4 phase into a T-pattern.

    Args:
        base_graph: A NX version of the input ZX graph.
        block_registry: The block registry being used in upstream.
        spider_id: The ID of the spider with pi/4 phase in the original input graph.
        phases: The phases of spiders in the input graph.
        qubits: A dictionary with the qubit number for each spider in the graph.
        rows: A dictionary with the row number for each spider in the graph.
        inputs: The list of inputs for the original input graph.
        t_pats: A dictionary with the lattice surgery patterns for previously-processed T-gates.
        msc_blocks: A dictionary containing the IDs of previously-processed cultivation blocks and their stretch factor.
        conditionals: A dictionary linking the pi/4 spider in the input graph with its respective conditional
        ante: A dictionary containing time-dependencies for previously-processed T-gates.

    """

    # Determine current max ID in graph
    max_id = max(base_graph.nodes())

    # Initialisation T-gate (MSC)
    if spider_id in inputs:
        # Remove phase of original node as it will get a pattern instead
        phases[spider_id] = 0

        # Add to MSC block to tracker
        msc_blocks[spider_id] = 3

        # Update graph node to a T
        base_graph.nodes[spider_id]["zx_block"] = block_registry.get_create(zx_type="T")

    else:
        # IDs for all spiders in sequence
        msc_id, xz_id = (max_id + 1, max_id + 2)

        # Update applicable trackers
        msc_blocks[msc_id] = 3
        t_pats[spider_id] = [(spider_id, msc_id), (spider_id, xz_id)]
        conditionals[spider_id] = xz_id
        ante[xz_id] = set([spider_id, msc_id])

        # Reset phase on original spider (it is getting a pattern instead)
        phases[spider_id] = 0

        # Attach Magic State & Conditional Cubes
        id_to_types = {msc_id: "T", xz_id: "XZ"}
        base_type = base_graph.nodes[spider_id]["zx_block"].zx_type
        for new_id in [msc_id, xz_id]:
            base_graph.add_node(
                new_id,
                zx_block=block_registry.get_create(zx_type=id_to_types[new_id]),
                original=False,
            )
            qubits[new_id] = qubits[spider_id] + (0 if new_id == msc_id else -0.5)
            rows[new_id] = rows[spider_id] - (0.3 if new_id == msc_id else -0.3)

            e_type = "SIMPLE" if (base_type == "Z" or new_id != msc_id) else "HADAMARD"
            base_graph.add_edge(spider_id, new_id, e_type=e_type, faux=False)
