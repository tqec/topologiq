"""Graph search algorithms used to create the primary queue and assist its management.

Usage:
    Call any function/class from a separate script.

"""

import networkx as nx
import numpy as np


#################
# QUEUE PRECALC #
#################
def queue_precalc(
    g: nx.Graph,
    first_id: int,
    rows: dict[int, int],
    qubits: dict[int, int],
    inputs: list[int],
    ordered_inputs: list[int],
    outputs: list[int],
    graph_traverse_mode: str,
    all_first_ids: list[int] = [],
    s_pats: dict[int, list[tuple[int, int] | None]] | None = None,
    t_pats: dict[int, list[tuple[int, int] | None]] | None = None,
    nx_cycles: list[list[int]] | None = None,
    priority_ports: bool = False,
) -> list[tuple[int, int]]:
    """Build queue using strategy defined in kwargs.

    Args:
        g: The base_graph for the current build.
        first_id: The spider ID at which to begin traversing (needed for some algorithms).
        rows: Spiders organised by row.
        qubits: Spiders organised by qubit.
        inputs: The inputs of the base graph.
        ordered_inputs: The inputs of the base graph organised by proximity.
        outputs: The inputs of the base graph.
        graph_traverse_mode: The graph traversing strategy.
        all_first_ids (optional): Other IDS to use as basis for queue (in BFS-layers strategy).
        s_pats (optional): A dictionary containing all IDs and edges in S-gate patterns.
        t_pats (optional): A dictionary containing all IDs and edges in T-gate patterns.
        nx_cycles (optional): Any previously identified cycles in graph if applicable.
        priority_ports: (optional): Include boundary/port IDs directly as part of cycle enqueueing.

    Returns:
        edge_queue: A list of (u, v) tuples to use as queue.

    """
    # Init empty edge queue
    edge_queue: list[tuple[int, int]] = []

    # Standard edge BFS
    if graph_traverse_mode == "bfs":
        edge_queue = list(nx.edge_bfs(g, first_id))

    # Standard edge BFS + cross edge priority
    if graph_traverse_mode == "bfs-cross":
        edge_queue = _queue_bfs_cross(g, first_id)

    # Cycles in circuit
    if graph_traverse_mode == "bfs-cycles":
        edge_queue = _queue_bfs_cycles(
            g, first_id, inputs, outputs, nx_cycles, priority_ports=priority_ports
        )

    # Layered BFS (multi-source BFS)
    if graph_traverse_mode == "bfs-layers":
        edge_queue = _queue_bfs_layers(
            g,
            first_id,
            qubits,
            rows,
            ordered_inputs,
            outputs,
            s_pats=s_pats,
            t_pats=t_pats,
        )

    # Layered BFS (circuit rows)
    if graph_traverse_mode == "bfs-rows":
        edge_queue = _queue_bfs_rows(
            g,
            first_id,
            rows,
            ordered_inputs,
            s_pats=s_pats,
            t_pats=t_pats,
        )

    # T-gate First Search (TFS): central qubit + T-gates -> S-gates, CNOTs, BFS remainder
    if graph_traverse_mode == "tfs":
        edge_queue = _queue_tfs(
            g,
            rows,
            qubits,
            inputs,
            all_first_ids=all_first_ids,
            s_pats=s_pats,
            t_pats=t_pats,
        )

    if not edge_queue:
        raise ValueError("No valid edge queue strategy was found or queue generation failed.")

    return edge_queue


####################
# QUEUE RATIONALES #
####################
def _queue_bfs_cross(
    g: nx.Graph,
    first_id: int,
    edge_queue: list[tuple[int, int]] | None = None,
    standard_edges: list[tuple[int, int]] | None = None,
    cross_edges: list[tuple[int, int]] | None = None,
    visited: set[int] = set(),
) -> list[tuple[int, int]]:
    """Build queue using a BFS with priority cross-edges strategy.

    Args:
        g: The base_graph for the current build.
        first_id: The spider ID at which to begin traversing (needed for some algorithms).
        edge_queue (optional): A pre-existing edge-queue with some edges already completed.
        standard_edges (optional): Pre-built NX BFS (avoids duplication if running in a different hander).
        cross_edges (optional): Pre-built list of cross edges (avoids duplication if running in a different hander).
        visited (optional): Pre-built list of visited nodes (avoids duplication if running in a different hander).

    Returns:
        edge_queue: A list of (u, v) tuples to use as queue.

    """

    # Instantiate empty edge queue if not given
    edge_queue = edge_queue if edge_queue else []

    # Get native NX queues to use as basis for construction
    standard_edges = standard_edges if standard_edges else list(nx.bfs_edges(g, first_id))

    if not cross_edges:
        edge_bfs = list(nx.edge_bfs(g, first_id))
        cross_edges = [e for e in edge_bfs if e not in standard_edges]
    else:
        cross_edges = []

    visited = visited if visited else set()
    for u, v in standard_edges:
        if (u, v) not in edge_queue and (v, u) not in edge_queue:
            [
                edge_queue.append((uu, vv))
                for uu, vv in cross_edges
                if (
                    (uu, vv) not in edge_queue
                    and (vv, uu) not in edge_queue
                    and uu in visited
                    and vv in visited
                )
            ]
            edge_queue.append((u, v))
            visited.update([u, v])

    return edge_queue


def _queue_bfs_rows(
    g: nx.Graph,
    first_id: int,
    rows: dict[int, int],
    ordered_inputs: list[int],
    s_pats: dict[int, list[tuple[int, int] | None]] | None = None,
    t_pats: dict[int, list[tuple[int, int] | None]] | None = None,
) -> list[tuple[int, int]]:
    """Build queue using a row by row graph traverse strategy.

    Args:
        g: The base_graph for the current build.
        first_id: The spider ID at which to begin traversing (needed for some algorithms)
        rows: Spiders with their respective row.
        ordered_inputs: The inputs of the base graph organised by proximity.
        all_first_ids (optional): Other IDS to use as basis for queue (in BFS-layers strategy).
        s_pats (optional): A dictionary containing the edges of each S-gate pattern in base graph.
        t_pats (optional): A dictionary containing the edges of each T-gate pattern in base graph.

    Returns:
        edge_queue: A list of (u, v) tuples to use as queue.

    """
    # Init empty edge queue and visited with first id
    edge_queue = []
    visited = set([first_id])
    visited_edges = set()

    # Resolve inputs > Find paths to all inputs
    if len(ordered_inputs) > 1:
        for n, v in enumerate(ordered_inputs):
            if v not in visited:
                if n == 0:
                    continue
                u = ordered_inputs[n - 1]

                if ((u, v) not in visited_edges) and ((v, u) not in visited_edges):
                    edge_queue.append((u, v))
                    visited_edges.add((u, v))
                    visited.add(v)

    # Resolve Cliffords > Sort spiders by row
    spiders_by_row: dict[int, list[int]] = {}
    for k, r in rows.items():
        if r in spiders_by_row:
            spiders_by_row[r].append(k)
        else:
            spiders_by_row[r] = [k]

    # Resolve Cliffords > Place spiders by row
    ordered_rows = sorted(list(spiders_by_row))
    for r in ordered_rows:
        hold_cnots = []
        spiders_in_row = spiders_by_row[r]
        for v in spiders_in_row:
            if v in s_pats or v in t_pats:
                continue
            neighs = g.neighbors(v)
            for u in neighs:
                if (u, v) in visited_edges or (v, u) in visited_edges:
                    continue
                if rows[u] < rows[v]:
                    if u in visited:
                        edge_queue.append((u, v))
                        visited.add(v)
                        visited_edges.add((u, v))
                if rows[u] == rows[v]:
                    hold_cnots.append((v, u))
        if hold_cnots:
            for u, v in hold_cnots:
                if (u, v) in visited_edges or (v, u) in visited_edges:
                    continue
                if v in s_pats or v in t_pats:
                    continue
                edge_queue.append((u, v))
                visited.add(v)
                visited_edges.add((u, v))

    # Inject S- and T patterns as soon as their base is accessible
    for k, pat in t_pats.items():
        # Determine the IDs that act as gateways to T-patterns
        flat_v = {i for u_v_pair in pat for i in u_v_pair}
        gateway_id = [i for i in g.neighbors(k) if i not in flat_v][0]

        # Determine last edge in queue where gateway_id is source
        related_edges = [(u, v) for u, v in edge_queue if v == gateway_id]
        inclusion_idx = edge_queue.index(related_edges[0])

        # Insert edge between connect ID and base of T-pattern
        edge_queue.insert(inclusion_idx + 1, (gateway_id, k))

        # Include T-pattern in queue
        for c, (u, v) in enumerate(pat):
            edge_queue.insert(inclusion_idx + c + 2, (u, v))

    for k, pat in s_pats.items():
        # Determine the IDs that act as gateways to S-patterns
        flat_v = {i for u_v_pair in pat for i in u_v_pair}
        gateway_id = [i for i in g.neighbors(k) if i not in flat_v][0]

        # Determine last edge in queue where gateway_id is source
        related_edges = [(u, v) for u, v in edge_queue if v == gateway_id]
        inclusion_idx = edge_queue.index(related_edges[0])

        # Insert edge between connect ID and base of T-pattern
        edge_queue.insert(inclusion_idx + 1, (gateway_id, k))

        # Include T-pattern in queue
        for c, (u, v) in enumerate(pat):
            edge_queue.insert(inclusion_idx + c + 2, (u, v))

    return edge_queue


def _queue_bfs_layers(
    g: nx.Graph,
    first_id: int,
    qubits: dict[int, int],
    rows: dict[int, int],
    inputs: list[int],
    outputs: list[int],
    s_pats: dict[int, list[tuple[int, int] | None]] | None = None,
    t_pats: dict[int, list[tuple[int, int] | None]] | None = None,
) -> list[tuple[int, int]]:
    """Build queue using a row by row graph traverse strategy.

    Args:
        g: The base_graph for the current build.
        first_id: The spider ID at which to begin traversing (needed for some algorithms)
        qubits: Spiders with their respective qubit.
        rows: Spiders with their respective row.
        inputs: The inputs of the base graph.
        outputs: The outputs of the base graph.
        all_first_ids (optional): Other IDS to use as basis for queue (in BFS-layers strategy).
        s_pats (optional): A dictionary containing the edges of each S-gate pattern in base graph.
        t_pats (optional): A dictionary containing the edges of each T-gate pattern in base graph.

    Returns:
        edge_queue: A list of (u, v) tuples to use as queue.

    """
    # Infer inputs from graph structure if not formally given
    if len(inputs) == 0:
        inputs = [first_id]

    # Init empty edge queue and visited with first id
    edge_queue = []
    visited = set([first_id])
    visited_edges = set()

    # Organise inputs by proximity
    inputs_cc = [i for i in inputs if i != first_id]
    ordered_inputs = [first_id]
    curr_src_id = first_id
    while len(inputs_cc) > 0:
        closest_input_id, min_distance = (None, None)
        for i in inputs_cc:
            d = nx.shortest_path_length(g, source=curr_src_id, target=i)
            if min_distance is None or d < min_distance:
                closest_input_id = i
                min_distance = d
        inputs_cc.remove(closest_input_id)
        ordered_inputs.append(closest_input_id)

    # Start by visiting all inputs
    if len(ordered_inputs) > 1:
        prev_in_id = None
        for in_id in ordered_inputs:
            if in_id not in visited:
                # Get path to current input
                path_to_in_id = nx.shortest_path(
                    g, source=first_id if prev_in_id is None else prev_in_id, target=in_id
                )
                u_v_to_t = [
                    (path_to_in_id[i - 1], s_id) for i, s_id in enumerate(path_to_in_id) if i != 0
                ]

                # Add any edges in path not already in edge_queue
                for u, v in u_v_to_t:
                    if ((u, v) not in visited_edges) and ((v, u) not in visited_edges):
                        edge_queue.append((u, v))
                        visited_edges.add((u, v))
                        visited.add(v)
                prev_in_id = in_id

    # Identify the last ID placed on each qubit
    last_id_per_qubit: dict[int, int] = {i: qubits[i] for i in ordered_inputs}
    for i in visited:
        qubit = qubits[i]
        if qubit in last_id_per_qubit:
            if rows[i] > rows[last_id_per_qubit[qubit]]:
                last_id_per_qubit[qubit] = i

    # Continue a multi-source BFS from there
    for layer in nx.bfs_layers(g, inputs):
        for i in layer:
            for n_id in nx.neighbors(g, i):
                if n_id in visited:
                    if ((n_id, i) not in visited_edges) and ((i, n_id) not in visited_edges):
                        edge_queue.append((n_id, i))
                        visited_edges.add((n_id, i))
                        visited.add(i)

    # Inject S- and T patterns as soon as their base is accessible
    shuffled_queue = []
    for u, v in edge_queue:
        if (u, v) not in shuffled_queue:
            u_neigh_ids = g.neighbors(u)
            t_base_id = None
            for n_id in u_neigh_ids:
                if n_id in t_pats:
                    t_base_id = n_id
            if t_base_id is not None:
                if (u, t_base_id) not in shuffled_queue:
                    shuffled_queue.append((u, t_base_id))
                [shuffled_queue.append((t_u, t_v)) for t_u, t_v in t_pats[t_base_id]]
                if (u, v) not in shuffled_queue:
                    shuffled_queue.append((u, v))
            else:
                if (u, v) not in shuffled_queue:
                    shuffled_queue.append((u, v))

    # Exchange edge queue for shuffled version if needed
    edge_queue = shuffled_queue

    return edge_queue


def _queue_bfs_cycles(
    g: nx.Graph,
    first_id: int,
    inputs: list[int],
    outputs: list[int],
    nx_cycles: list[list[int]] | None = None,
    priority_ports: bool = False,
) -> list[tuple[int, int]]:
    """Build queue using a BFS with priority cross-edges strategy.

    Args:
        g: The base_graph for the current build.
        first_id: The spider ID at which to begin traversing (needed for some algorithms).
        inputs: The inputs of the base graph.
        outputs: The outputs of the base graph.
        nx_cycles (optional): Any previously identified cycles in graph if applicable.
        priority_ports: (optional): Include boundary/port IDs directly as part of cycle enqueueing.

    Returns:
        edge_queue: A list of (u, v) tuples to use as queue.

    """

    def _distance_to_cycle(cycle, path_lens):
        d = [path_lens[n] for n in cycle if n in path_lens]
        return min(d) if d else np.info

    # Fallback to standard BFS if circuit has no cycles
    if nx_cycles is None:
        return list(nx.edge_bfs(g, first_id))

    # Initialise key objects
    edge_queue: list[tuple[int, int]] = []
    visited: set[int] = set([first_id])
    visited_edges: set[tuple[int, int]] = set()
    cycle_leader_id = None

    # Get native NX queue as basis for construction
    edge_bfs = list(nx.edge_bfs(g, first_id))

    # Check that first ID is in first cycle
    if first_id not in nx_cycles[0]:
        _, path_to_first_cycle = nx.multi_source_dijkstra(g, sources=nx_cycles[0], target=first_id)
        path_to_first_cycle = list(reversed(path_to_first_cycle))
        for i, spider_id in enumerate(path_to_first_cycle):
            if i == 0:
                continue
            edge_queue.append((path_to_first_cycle[i - 1], spider_id))
            visited_edges.add((path_to_first_cycle[i - 1], spider_id))
            visited.add(spider_id)
    else:
        path_to_first_cycle = [first_id]

    # Iteratively add cycles to edge_queue
    for cycle in nx_cycles:
        # Start by defining most NB! spider in cycle
        if cycle_leader_id:
            new_cycle_leader_id = None
            max_degree_in_round = 0
            for cycle_member_id in cycle:
                if cycle_member_id in visited:
                    cycle_member_degree = g.degree[cycle_member_id]
                    if not new_cycle_leader_id or cycle_member_degree > max_degree_in_round:
                        new_cycle_leader_id = cycle_member_id
            cycle_leader_id = new_cycle_leader_id
        else:
            cycle_leader_id = path_to_first_cycle[-1]

        # If no cycle leader is found cycle is disconnected and needs to be connected
        # This is expensive but one wouldn't want to use this queue strategy for
        # circuits with many disconnected cycles.
        if not cycle_leader_id:
            shortest_path = None
            for cycle_member_id in cycle:
                shortest_paths_to_cycle_member = nx.single_target_shortest_path(g, cycle_member_id)

                iter_min_len = np.inf
                for k, v in shortest_paths_to_cycle_member.items():
                    if k not in visited:
                        continue

                    path_len = len(v)
                    if path_len == 1:
                        continue

                    if path_len < iter_min_len:
                        iter_min_len = path_len
                        iter_shortest_path = v

                if not shortest_path and not iter_shortest_path:
                    continue

                if iter_shortest_path:
                    if not shortest_path or (len(iter_shortest_path) < len(shortest_path)):
                        shortest_path = iter_shortest_path

            if shortest_path:
                cycle_leader_id = shortest_path[-1]

            first = True
            for i, spider_id in enumerate(shortest_path):
                if first:
                    first = False
                    continue
                if ((shortest_path[i - 1], spider_id) not in visited_edges) and (
                    (spider_id, shortest_path[i - 1]) not in visited_edges
                ):
                    edge_queue.append((shortest_path[i - 1], spider_id))
                    visited_edges.add((shortest_path[i - 1], spider_id))
                    visited.add(spider_id)

        # BFS through current cycle
        cycle_subgraph = g.subgraph(cycle)
        cycle_bfs = nx.edge_bfs(cycle_subgraph, cycle_leader_id)

        # Add cycle BFS to edge queue
        for u, v in cycle_bfs:
            if ((u, v) not in visited_edges) and ((v, u) not in visited_edges):
                edge_queue.append((u, v))
                visited_edges.add((u, v))
                visited.add(v)

            # Add any boundaries attached to `v`
            if priority_ports is True:
                u_boundary_neighs = [i for i in g.neighbors(u) if i in [*inputs, *outputs]]
                if u_boundary_neighs != []:
                    for i in u_boundary_neighs:
                        if i in visited:
                            continue
                        if ((u, i) not in visited_edges) and ((i, u) not in visited_edges):
                            edge_queue.append((u, i))
                            visited_edges.add((u, i))
                            visited.add(i)

        # Add boundary for last `v` if there is one
        if priority_ports is True:
            last_v_boundary_neighs = [i for i in g.neighbors(v) if i in [*inputs, *outputs]]
            if last_v_boundary_neighs != []:
                for i in last_v_boundary_neighs:
                    if i in visited:
                        continue
                    if ((v, i) not in visited_edges) and ((i, v) not in visited_edges):
                        edge_queue.append((v, i))
                        visited_edges.add((v, i))
                        visited.add(i)

    # Loop over all edges of graph picking up non-completed spiders
    hold_these_edges = []
    for u, v in edge_bfs:
        if (u, v) not in visited_edges and (v, u) not in visited_edges:
            if u in visited:
                edge_queue.append((u, v))
                visited_edges.add((u, v))
                if v not in visited:
                    visited.add(v)
            elif v in visited:
                edge_queue.append((v, u))
                visited_edges.add((v, u))
                if u not in visited:
                    visited.add(u)
            else:
                hold_these_edges.append((v, u))

    if hold_these_edges:
        hold_these_edges_copy = hold_these_edges.copy()
        while hold_these_edges_copy:
            for u, v in hold_these_edges:
                if u in visited:
                    edge_queue.append((u, v))
                    visited_edges.add((u, v))
                    visited.add(v)
                    hold_these_edges_copy.remove((u, v))
                elif v in visited:
                    edge_queue.append((v, u))
                    visited_edges.add((v, u))
                    visited.add(u)
                    hold_these_edges_copy.remove((u, v))

    return edge_queue


def _queue_tfs(
    g: nx.Graph,
    rows: dict[int, int],
    qubits: dict[int, int],
    inputs: list[int],
    all_first_ids: list[int] = [],
    s_pats: dict[int, list[tuple[int, int] | None]] | None = None,
    t_pats: dict[int, list[tuple[int, int] | None]] | None = None,
) -> list[tuple[int, int]]:
    """Build queue using strategy defined in kwargs.

    Args:
        g: The base_graph for the current build.
        first_id: The spider ID at which to begin traversing (needed for some algorithms)
        rows: Spiders organised by row.
        qubits: Spiders organised by qubit.
        inputs: The inputs of the base graph.
        graph_traverse_mode: The graph traversing strategy.
        all_first_ids (optional): Other IDS to use as basis for queue (in BFS-layers strategy)
        s_pats (optional): A dictionary containing all IDs and edges in S-gate patterns.
        t_pats (optional): A dictionary containing all IDs and edges in T-gate patterns.

    Returns:
        edge_queue: A list of (u, v) tuples to use as queue.

    """

    # Strategy only works if first_spider is an input
    if not inputs:
        raise ValueError(
            "CNOT cycles graph traversing requires the base graph to have at least one input"
        )

    # Initialise key objects
    edge_queue: list[tuple[int, int]] = []
    visited = set([all_first_ids[0]])
    visited_edges: set[tuple[int, int]] = set()
    central_qubit = qubits[all_first_ids[0]]

    # Traverse central qubit
    spiders_by_qubit_row: dict[int, list[tuple[int, int]]] = {}
    for spider_id, qubit_number in qubits.items():
        if qubit_number not in spiders_by_qubit_row:
            spiders_by_qubit_row[qubit_number] = [spider_id]
        else:
            spiders_by_qubit_row[qubit_number].append(spider_id)

    spiders_by_qubit_row_sorted = {
        k: sorted(v, key=lambda x: rows[x]) for k, v in spiders_by_qubit_row.items()
    }

    hold_cnots = []
    for spider_id in spiders_by_qubit_row_sorted[central_qubit]:
        neighs = g.neighbors(spider_id)
        for neigh_id in neighs:
            if rows[neigh_id] < rows[spider_id]:
                if neigh_id in visited and (neigh_id, spider_id) not in edge_queue:
                    edge_queue.append((neigh_id, spider_id))
                    visited.add(spider_id)
                    visited_edges.add((neigh_id, spider_id))
            if rows[neigh_id] == rows[spider_id]:
                if (spider_id, neigh_id) not in edge_queue and (
                    neigh_id,
                    spider_id,
                ) not in edge_queue:
                    hold_cnots.append((spider_id, neigh_id))

    # Resolve T-gates
    if t_pats:
        for t_pattern in t_pats.values():
            # If first edge in a T-pattern is in visited, all T-pattern is in visited
            if t_pattern[0] not in visited_edges:
                # Get path to first spider in T-pattern
                _, path_to_t = nx.multi_source_dijkstra(g, visited, target=t_pattern[0][0])
                u_v_to_t = [(path_to_t[i - 1], s_id) for i, s_id in enumerate(path_to_t) if i != 0]

                # Add any edges in path not already in edge_queue
                for u, v in u_v_to_t:
                    if ((u, v) not in visited_edges) and ((v, u) not in visited_edges):
                        edge_queue.append((u, v))
                        visited_edges.add((u, v))
                        visited.add(v)

                # Add the T-pattern
                edge_queue.extend(t_pattern)
                visited_edges.update(t_pattern)

    # Resolve S-gates
    if s_pats:
        for s_pattern in s_pats.values():
            # If first edge in a T-pattern is in visited, all T-pattern is in visited
            if s_pattern[0] not in visited_edges:
                # Get path to first spider in T-pattern
                _, path_to_t = nx.multi_source_dijkstra(g, visited, target=s_pattern[0][0])
                u_v_to_t = [(path_to_t[i - 1], s_id) for i, s_id in enumerate(path_to_t) if i != 0]

                # Add any edges in path not already in edge_queue
                for u, v in u_v_to_t:
                    if ((u, v) not in visited_edges) and ((v, u) not in visited_edges):
                        edge_queue.append((u, v))
                        visited_edges.add((u, v))
                        visited.add(v)

                # Add the T-pattern
                edge_queue.extend(s_pattern)
                visited_edges.update(s_pattern)

    # Add any remaining CNOTs from central qubit
    if hold_cnots:
        for u, v in hold_cnots:
            if ((u, v) not in visited_edges) and ((v, u) not in visited_edges):
                edge_queue.append((u, v))
                visited.add(v)
                visited_edges.add((u, v))

    edge_queue = _bfs_remainder(g, visited, visited_edges, edge_queue, qubits)

    return edge_queue


def _bfs_remainder(
    g: nx.Graph,
    visited: set,
    visited_edges: set[tuple[int, int]],
    edge_queue: list[tuple[int, int]],
    qubits: dict[int, int],
    t_pats: dict[int, list[tuple[int, int] | None]] = {},
):
    """Traverse rest of the graph using BFS."""

    num_t_gate_edges = (len(t_pats) * 4) if t_pats else 0
    while len(edge_queue) < (len(g.edges()) - num_t_gate_edges):
        add_to_visited = []
        cross_edges = []
        for spider_id in visited:
            neighs = g.neighbors(spider_id)
            if spider_id in t_pats:
                continue
            for neigh_id in neighs:
                if qubits[spider_id] == qubits[neigh_id]:
                    if (spider_id in visited or neigh_id in visited) and (
                        (spider_id, neigh_id) not in visited_edges
                        and (neigh_id, spider_id) not in visited_edges
                    ):
                        edge_queue.append((spider_id, neigh_id))
                        visited_edges.add((spider_id, neigh_id))
                        if spider_id not in visited:
                            add_to_visited.append(spider_id)
                        if neigh_id not in visited:
                            add_to_visited.append(neigh_id)
                elif (spider_id, neigh_id) not in visited_edges and (
                    neigh_id,
                    spider_id,
                ) not in visited_edges:
                    cross_edges.append((spider_id, neigh_id))
                    visited_edges.add((spider_id, neigh_id))
                    add_to_visited.append(neigh_id)

        edge_queue.extend(list(cross_edges))
        visited.update(add_to_visited)

    # Add T-gates
    if t_pats:
        alt_edge_queue: list[tuple[int, int]] = []
        for u, v in edge_queue:
            alt_edge_queue.append((u, v))
            if v in t_pats and t_pats[v][0] not in visited_edges:
                alt_edge_queue.extend(t_pats[v])
                visited_edges.update([(u, v) for u, v in t_pats[v]])
        edge_queue = alt_edge_queue

    return edge_queue


#######
# AUX #
#######
def get_nx_cycles(g: nx.Graph, first_id: int, graph_traverse_mode: str) -> list[list[int]] | None:
    """Get the NX cycles in graph.

    Args:
        g: The base_graph for the current build.
        first_id: The spider ID at which to begin traversing (needed for some algorithms).
        graph_traverse_mode: The graph traversing strategy.

    Returns:
        nx_cycles: NX cycles in the graph if applicable

    """

    # Facility to calculate the distance between a node and a cycle
    def _distance_to_cycle(cycle, path_lens):
        d = [path_lens[n] for n in cycle if n in path_lens]
        return min(d) if d else np.info

    # Get and rotate cycles if using BFS cycles as graph traverse strategy
    if graph_traverse_mode == "bfs-cycles":
        nx_cycles_init = nx.cycle_basis(g, first_id)
        if first_id not in nx_cycles_init[0]:
            path_lens = nx.single_source_shortest_path_length(g, first_id)
            nx_cycles = sorted(
                nx_cycles_init, key=lambda x: (_distance_to_cycle(x, path_lens), len(x))
            )
        else:
            nx_cycles = nx_cycles_init
    # Set cycles to `None` if not using BFS cycles as graph traverse strategy
    else:
        nx_cycles = None

    return nx_cycles
