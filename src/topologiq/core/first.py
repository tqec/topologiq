"""Query and creation utilities used to define and place the first cube.

Usage:
    Call any function/class from a separate script.

"""

import networkx as nx

from topologiq.utils.classes import StandardCoord


def pick_first_id(
    base_graph: nx.Graph,
    first_id_strategy: str,
    qubits: dict[int, int],
    rows: dict[int, int],
    inputs: list[int],
    s_gates: dict[int, list[tuple[int, int] | None]] | None = None,
    t_gates: dict[int, list[tuple[int, int] | None]] | None = None,
    override: int | list[int] | None = None,
) -> tuple[int, tuple[int]]:
    """Pick a node for use as starting point by outer graph manager BFS.

    Args:
        base_graph: The BlockGraph being built.
        first_id_strategy (optional): Strategy for selecting the ID of the first spider processed by the algorithm.
        qubits: All spider IDs in graph organised by qubit.
        rows: All spider IDs in graph organised by row.
        inputs: A list of spiders formally declared as graph inputs.
        s_gates (optional): A dictionary containing all IDs and edges in S-gate patterns.
        t_gates (optional): A dictionary containing all IDs and edges in T-gate patterns.
        override (optional): A specific value to return as first ID or IDs

    Returns:
        first_id: ID of node with highest closeness centrality or random ID from list of highest centrality.
        all_first_ids: A list of other IDs to use as first ID in a multi-source run.

    """
    # Terminate if graph is empty
    if not base_graph.nodes:
        raise ValueError("ERROR: base_graph.nodes() empty. Graph appears empty.")

    # Return the override if applicable
    if override:
        if isinstance(override, int):
            return override, [override]
        elif isinstance(override, list):
            return override[0], override
        else:
            raise ValueError("Override first ID must be integer or list of integers.")

    # Select first ID/IDs according to `first_id_strategy`.
    all_first_ids = None
    if first_id_strategy == "first-spider":
        # Input with lowest ID
        if inputs:
            all_first_ids = sorted(inputs)
            first_id = all_first_ids[0]
        # Alternatively, lowest ID on lowest row
        else:
            ids_by_row = {}
            for i, r in rows.items():
                if r in ids_by_row:
                    ids_by_row[r].append(i)
                else:
                    ids_by_row[r] = [i]
            min_row = min(ids_by_row)
            all_first_ids = ids_by_row[min_row]
            first_id = all_first_ids[0]

        # Lowest IDs fallback
        if not all_first_ids:
            first_id = sorted([n_id for n_id in base_graph.nodes()])[0]
            all_first_ids = [first_id]

    elif first_id_strategy == "central-qubit":
        # Extract T-gate patterns to single list
        all_ids_in_t_gates = [i for pat in t_gates.values() for i in pat]

        # Tracker for edges across qubits
        q_to_q_edges: dict[int, dict[int, list[int]]] = {}

        # Tracker for first IDs for each qubit
        infer_inputs_from_id = False
        if inputs:
            q_first_ids: dict[int, int] = {qubits[i]: i for i in inputs}
        else:
            infer_inputs_from_id = True
            q_first_ids: dict[int, int] = {}

        # Loop over nodes detecting edges to other qubits
        for node_id in base_graph.nodes():
            # Skip if spider is part of S- or T-gate pattern
            if node_id in s_gates or node_id in all_ids_in_t_gates:
                continue

            # Add qubit to tracker if qubit has never been visited
            if qubits[node_id] not in q_to_q_edges:
                q_to_q_edges[qubits[node_id]] = []
                if infer_inputs_from_id:
                    q_first_ids[qubits[node_id]] = node_id

            # Add to qubit-to-qubit tracker if edge goes out of qubit
            for neigh_id in base_graph.neighbors(node_id):
                if qubits[node_id] != qubits[neigh_id]:
                    q_to_q_edges[qubits[node_id]].append(neigh_id)

        # Sort the connection tracker based on number of edges to other qubits
        q_to_q_edges_sorted = sorted(
            q_to_q_edges.items(), key=lambda item: len(item[1]), reverse=True
        )
        # Get the corresponding inputs for each qubit
        all_first_ids = [q_first_ids[q] for q, _ in q_to_q_edges_sorted if q in q_first_ids]
        first_id = all_first_ids[0]
        all_first_ids = [first_id]

    elif first_id_strategy == "multi-input":
        if not inputs:
            raise ValueError("Multi-input first ID strategy requires inputs.")
        all_first_ids = inputs
        first_id = inputs[0]

    else:
        raise ValueError("ERROR @ pick_first_id. Invalid selection strategy.")

    return first_id, all_first_ids


def pick_first_kind(
    base_graph: nx.Graph,
    all_first_ids: list[int],
    override: str | None = None,
) -> tuple[str, list[str]]:
    """Determine the iID and kind of the first block to place in 3D space.

    Args:
        base_graph: The BlockGraph being built.
        all_first_ids: A list of other IDs to use as first ID in a multi-source run.
        override: Override value to ensure a predetermined kind.

    Returns:
        first_kind: Kind of the first block to place in 3D space
        all_first_kinds: A dictionary of `ID:kind` for all first blocks of a multi-source run.

    """

    # Return override if applicable
    if override:
        return override, [override]

    # Pull the ZX block of first ID
    all_first_kinds = []
    for i in all_first_ids:
        zx_block = base_graph.nodes[i].get("zx_block")
        zx_type = zx_block.zx_type

        # Assign tentative kinds manually if special block
        if zx_type in ["Y", "T", "XZ"]:
            first_kind = (zx_block.zx_type * 2) + "O"
        else:
            tentative_kinds = base_graph.nodes[i].get("zx_block").get_fulfillment_kinds
            first_kind = tentative_kinds[0]
        all_first_kinds.append(first_kind)
    first_kind = all_first_kinds[0]

    return first_kind, all_first_kinds


def pick_first_coords(bound_x: int, bound_y: int, graph_traverse_mode: str = "") -> StandardCoord:
    """Define the coordinates for the first placement."""
    return (
        0 if bound_x <= 1 else bound_x // 2,
        0 if bound_y <= 1 else bound_y // 2,
        1 if graph_traverse_mode != "bfs-rows" else 0,
    )
