"""Tailored re-implementation of NX's `multi_source_dijkstra_path` search with additional constraints."""

from collections.abc import Callable
from heapq import heappop, heappush
from itertools import count

import networkx as nx

from topologiq.utils.classes import StandardCoord


############
# DISPATCH #
############
def multi_source_dijkstra_path(
    g: nx.Graph,
    sources: set[int],
    target_ids: set[int],
    target_zx_type: str,
    cutoff: int | float | None = None,
    weight: str | Callable = "weight",
    node_coords: dict[int, StandardCoord] = {},
    forbidden_coords: set[StandardCoord] = set(),
    hdm: bool = False,
):
    """Find shortest weighted paths in `g` from a given set of source nodes.

    Re-implements NX `multi_source_dijkstra_path` to consider block coordinates and
        block type counts. Original implementation available at:
        `.../networkx/algorithms/shortest_paths/weighted.py`.

    Args:
        g: NetworkX graph
        sources: non-empty set of nodes
            Starting nodes for paths. If this is just a set containing a
            single node, then all paths computed by this function will start
            from that node. If there are two or more nodes in the set, the
            computed paths may begin from any one of the start nodes.
        target_ids: A set with an arbitrary number of IDs that can act as target.
        target_zx_type: The ZX type of the target ID.
        cutoff: integer or float, optional
            Length (sum of edge weights) at which the search is stopped.
            If cutoff is provided, only return paths with summed weight <= cutoff.
        weight: string or function to use for weighing edges.
            If string, then edge weights will be accessed via the
                edge attribute with this key (that is, the weight of the edge
                joining `u` to `v` will be ``g.edges[u, v][weight]``). If no
                such edge attribute exists, the weight of the edge is assumed to
                be one.
            If function, the weight of an edge is the value
                returned by the function. The function must accept exactly three
                positional arguments: the two endpoints of an edge and the
                dictionary of edge attributes for that edge. The function must
                return a number or None to indicate a hidden edge.
        node_coords: The coordinates of all nodes in `g`.
        forbidden_coords: A set with coordinates to avoid.
        e_types: The types of all edges in `g`.
        hdm: Whether the path being search has a Hadamard.

    Returns:
        paths : dictionary
            Dictionary of shortest paths keyed by target.

    Raises:
        ValueError: If `sources` is empty.
        NodeNotFound: If any of `sources` is not in `g`.

    """
    _, path = multi_source_dijkstra(
        g,
        sources,
        cutoff=cutoff,
        weight=weight,
        node_coords=node_coords,
        forbidden_coords=forbidden_coords,
        hdm=hdm,
        target_ids=target_ids,
        target_zx_type=target_zx_type,
    )
    return path


###############
# PATH SEARCH #
###############
def multi_source_dijkstra(
    g: nx.Graph,
    sources: set[int],
    target: int | None = None,
    cutoff: int | float | None = None,
    weight: str | Callable = "weight",
    node_coords: dict[int, StandardCoord] = {},
    forbidden_coords: set[StandardCoord] = set(),
    forbidden_paths: list[list[int]] = [],
    hdm: bool = False,
    target_ids: set[int] | None = None,
    target_zx_type: str | None = None,
):
    """Find shortest weighted paths and lengths from a given set of source nodes.

    Re-implements NX ` multi_source_dijkstra` to consider block coordinates and
        block type counts. Original implementation available at:
        `.../networkx/algorithms/shortest_paths/weighted.py`.

    Args:
        g: NetworkX graph
        sources: Starting nodes for paths. If this is just a set containing a
            single node, then all paths computed by this function will start
            from that node. If there are two or more nodes in the set, the
            computed paths may begin from any one of the start nodes.
        target : Ending node for path
        target_type: The ZX type of the target node.
        cutoff: Length (sum of edge weights) at which the search is stopped.
            If cutoff is provided, only return paths with summed weight <= cutoff.
        weight: string or function to use for weighing edges.
            If string, then edge weights will be accessed via the
                edge attribute with this key (that is, the weight of the edge
                joining `u` to `v` will be ``g.edges[u, v][weight]``). If no
                such edge attribute exists, the weight of the edge is assumed to
                be one.
            If function, the weight of an edge is the value
                returned by the function. The function must accept exactly three
                positional arguments: the two endpoints of an edge and the
                dictionary of edge attributes for that edge. The function must
                return a number or None to indicate a hidden edge.
        node_coords: The coordinates of all nodes in `g`.
        forbidden_coords: A set with coordinates to avoid.
        forbidden_paths: A list of paths to avoid.
        e_types: The types of all edges in `g`.
        hdm: Whether the path being search has a Hadamard.
        target_ids: A set with an arbitrary number of IDs that can act as target.
        target_zx_type: The ZX type of the target ID.

    Returns:
        distance, path : pair of dictionaries, or numeric and list
            If target is None, returns a tuple of two dictionaries keyed by node.
                The first dictionary stores distance from one of the source nodes.
                The second stores the path from one of the sources to that node.
            If target is not None, returns a tuple of (distance, path) where
                distance is the distance from source to target and path is a list
                representing the path from source to target.

    Raises:
        ValueError: If `sources` is empty.
        NodeNotFound: If any of `sources` is not in `g`.

    """
    if not sources:
        raise ValueError("sources must not be empty")
    for s in sources:
        if s not in g:
            raise nx.NodeNotFound(f"Node {s} not found in graph")
    if target in sources:
        return (0, [target])
    weight = _weight_function(g, weight)
    paths = {source: [source] for source in sources}  # dictionary of paths
    while True:
        dist = _dijkstra_multisource(
            g,
            sources,
            weight,
            paths=paths,
            cutoff=cutoff,
            target=target,
            node_coords=node_coords,
            forbidden_coords=forbidden_coords,
            forbidden_paths=forbidden_paths,
            hdm=hdm,
            target_ids=target_ids,
            target_zx_type=target_zx_type,
        )

        if target is None:
            return (dist, paths)
        try:
            return (dist[target], paths[target])
        except KeyError as err:
            raise nx.NetworkXNoPath(f"No path to {target}.") from err


def _dijkstra_multisource(
    g: nx.Graph,
    sources: set[int],
    weight: Callable = "weight",
    pred: dict[int, list[int]] | None = None,
    paths: dict[int, list[int]] | None = None,
    cutoff: int | float | None = None,
    target: int | None = None,
    node_coords: dict[int, StandardCoord] = {},
    forbidden_coords: set[StandardCoord] = set(),
    forbidden_paths: list[list[int]] = [],
    hdm: bool = False,
    target_ids: set[int] | None = None,
    target_zx_type: str | None = None,
) -> dict[int, int]:
    """Use Dijkstra's algorithm to find shortest weighted paths.

    Re-implements NX `_dijkstra_multisource` to consider block coordinates and
        block type counts. Original implementation available at:
        `.../networkx/algorithms/shortest_paths/weighted.py`.

    Args:
        g : NetworkX graph
        sources : Starting nodes for paths. If this is just an iterable containing
            a single node, then all paths computed by this function will
            start from that node. If there are two or more nodes in this
            iterable, the computed paths may begin from any one of the start
            nodes.
        weight: Function with (u, v, data) input that returns that edge's weight
            or None to indicate a hidden edge
        pred: dict to store a list of predecessors keyed by that node
            If None, predecessors are not stored.
        paths: dict to store the path list from source to each node, keyed by node.
            If None, paths are not stored.
        target : Ending node for path. Search is halted when target is found.
        target_type: The ZX type of the target node.
        cutoff : Length (sum of edge weights) at which the search is stopped.
            If cutoff is provided, only return paths with summed weight <= cutoff.
        node_coords: The coordinates of all nodes in `g`.
        forbidden_coords: A set with coordinates to avoid.
        forbidden_paths: A list of paths to avoid.
        hdm: Whether the path being search has a Hadamard.
        target_ids: A set with an arbitrary number of IDs that can act as target.
        target_zx_type: The ZX type of the target ID.

    Returns:
        distance : A mapping from node to shortest distance to that node from one
            of the source nodes.

    Raises:
        NodeNotFound: If any of `sources` is not in `g`.


    """
    g_succ = g._adj  # For speed-up (and works for both directed and undirected graphs)

    dist = {}  # dictionary of final distances
    seen = {}
    # fringe is heapq with 3-tuples (distance,c,node)
    # use the count c to avoid comparing nodes (may not be able to)
    c = count()
    fringe = []
    for source in sources:
        seen[source] = 0
        heappush(fringe, (0, next(c), source))
    while fringe:
        (d, _, v) = heappop(fringe)
        if v in dist:
            continue  # already searched this node.
        dist[v] = d
        if v == target:
            break
        for u, e in g_succ[v].items():
            # Avoid more than one Hadamard
            if hdm is True:
                if len(paths[v]) <= 1:
                    if e["e_type"] != "HADAMARD":
                        continue
                e_types = [
                    g[paths[v][idx - 1]][i]["e_type"] for idx, i in enumerate(paths[v]) if idx != 0
                ]
                hdm_count = e_types.count("HADAMARD")
                if hdm_count >= 1 and e["e_type"] == "HADAMARD":
                    continue

            # Avoid forbidden coords
            if node_coords[u] in forbidden_coords:
                continue

            # Avoid repeat coords
            if v in paths:
                p_coords = {node_coords[i] for i in paths[v]}
                if node_coords[u] in p_coords:
                    continue

            # Calculate other costs
            cost = weight(v, u, e)
            if cost is None:
                continue

            # Avoid taking last step in a forbidden path
            if paths[v] + [u] in forbidden_paths:
                continue

            # Avoid overshooting cutoff distance
            vu_dist = dist[v] + cost
            if cutoff is not None:
                if vu_dist > cutoff:
                    continue

            # Ensure last block in T pattern is appropriately placed
            if target_zx_type == "T":
                if v in target_ids and vu_dist > cutoff - 1:
                    if node_coords[u][-1] >= node_coords[v][-1]:
                        continue

            if u in dist:
                u_dist = dist[u]
                if vu_dist < u_dist:
                    raise ValueError("Contradictory paths found:", "negative weights?")
                elif pred is not None and vu_dist == u_dist:
                    pred[u].append(v)
            elif u not in seen or vu_dist < seen[u]:
                seen[u] = vu_dist
                heappush(fringe, (vu_dist, next(c), u))
                if paths is not None:
                    paths[u] = paths[v] + [u]
                if pred is not None:
                    pred[u] = [v]
            elif vu_dist == seen[u]:
                if pred is not None:
                    pred[u].append(v)

    # The optional predecessor and path dictionaries can be accessed
    # by the caller via the pred and paths objects passed as arguments.
    return dist


###################
# WEIGHT FUNCTION #
###################
def _weight_function(g: nx.Graph, weight: str | Callable, p: list[int] = [], hdm: bool = False):
    """Return a function that returns the weight of an edge.

    Re-implements NX Dijkstra's `_weight_function` to consider block coordinates and
        block type counts. Original implementation available at:
        `.../networkx/algorithms/shortest_paths/weighted.py`.

    Args:
        g: NetworkX graph.
        weight: string or function determining the weight of an edge.
            If it is callable, `weight` itself is returned.
            If it is a string, it is assume as a request to return a
            weight tailored to the needs of Topologiq, considering
            no repeat coordinates in path and at most one Hadamard if
            edge requires Hadamards.
        p: The path pre-existing the edge being checked
        hdm: Whether the path should include one (and only one) Hadamard

    Returns: A callable that accepts exactly three inputs:
        a node, an node adjacent to the first one, and the edge attribute
        dictionary for the eedge joining those nodes. That function returns
        a number representing the weight of an edge.

        If `g` is a multigraph, and `weight` is not callable, the
        minimum edge weight over all parallel edges is returned. If any edge
        does not have an attribute with key `weight`, it is assumed to
        have weight one.

    """
    if callable(weight):
        return weight
    # If the weight keyword argument is not callable, we assume it is a
    # string representing the edge attribute containing the weight of
    # the edge.
    if g.is_multigraph():
        return lambda u, v, d: min(attr.get(weight, 1) for attr in d.values())

    return lambda u, v, data: data.get(weight, 1)
