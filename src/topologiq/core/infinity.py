"""Infinity path search and related utilities.

Usage:
    Call any function/class from a separate script.

"""

import networkx as nx

from topologiq.core.mgraph import MetaGraph
from topologiq.utils.classes import StandardCoord


###############
# PATH SEARCH #
###############
def get_infinity_p(
    mgraph: MetaGraph,
    infinity_subgraph: nx.Graph,
    mgraph_u_ids: list[int],
    forbid_coords: set[StandardCoord] = set(),
    infinity_policy=1,
) -> list[int]:
    """Calculate a single infinity path from all possible sources to an arbitrary ID.

    Args:
        mgraph: The `MetaGraph` for the current build.
        infinity_subgraph: A subgraph of the `MetaGraph` filtered for nodes infinity paths can use.
        mgraph_u_ids: All possible source IDs for the infinity path.
        forbid_coords: Coordinates that the infinity path should avoid.
        infinity_policy (optional): Negative for downwards (in time) path, zero for either, positive for upwards paths.

    """

    # Create an empty list for edges that risk repeat coordinates in paths
    forbidden_edges, all_u_coords = ([], [])

    def custom_weights(u: int, v: int, _: dict):
        """Calculate the weights for the path search function."""
        if u not in all_coords or v not in all_coords:
            return None

        if all_coords[u] in forbid_coords:
            return None

        if all_coords[v] in forbid_coords:
            return None

        if "_sentinel_" not in (u, v):
            if ((mgraph.g.nodes[u]["coords"] in all_u_coords) is True) and (
                (mgraph.g.nodes[v]["coords"] in all_u_coords) is True
            ):
                return None

        if (u, v) in forbidden_edges:
            return None

        return 1

    # Get a path from any ID to infinity
    for u in mgraph_u_ids:
        # Add taken coords to any incoming infinity paths clashes
        forbid_coords = forbid_coords | {mgraph.g.nodes[i]["coords"] for i in mgraph.taken_ids}
        forbid_coords.discard(mgraph.g.nodes[u]["coords"])

        # Create an array with coords of all u_ids to ensure only one is hit
        all_u_coords = [mgraph.g.nodes[i]["coords"] for i in mgraph_u_ids]

        # Default to empty path
        path_to_sentinel = []

        # Add a `sentinel` node "behind" infinity nodes
        applicable_infinity_ids = set()
        if infinity_policy == 1:
            applicable_infinity_ids = applicable_infinity_ids | mgraph.infinity_ids_top
        elif infinity_policy == -1:
            applicable_infinity_ids = applicable_infinity_ids | mgraph.infinity_ids_bottom
        elif infinity_policy == 0:
            applicable_infinity_ids = mgraph.infinity_ids_top | mgraph.infinity_ids_bottom
        elif infinity_policy in [-2, -3, -4]:
            z_adjust = 1 if infinity_policy == -2 else 3
            applicable_infinity_ids = applicable_infinity_ids | mgraph.infinity_ids_bottom
            for i, coords in infinity_subgraph.nodes(data="coords"):
                if coords is None or coords in mgraph.taken_coords:
                    continue
                _, _, u_z = mgraph.g.nodes[u]["coords"]
                _, _, inf_z = coords
                if inf_z <= u_z - z_adjust:
                    applicable_infinity_ids.add(i)

        sentinel = "_sentinel_"
        infinity_subgraph.add_node(sentinel, mgraph_ids=[], coords=None, original=False)
        [
            infinity_subgraph.add_edge(i, sentinel, e_type="SIMPLE", weight=0)
            for i in applicable_infinity_ids
        ]

        # Get shortest path to sentinel or return empty list
        repeat = True
        try:
            all_coords = nx.get_node_attributes(infinity_subgraph, "coords")
            while repeat:
                path_to_sentinel = nx.astar_path(
                    infinity_subgraph,
                    source=u,
                    target=sentinel,
                    weight=custom_weights,
                )

                # Ensure path has no repeat coordinates
                if path_to_sentinel:
                    p_coords = [mgraph.g.nodes[i]["coords"] for i in path_to_sentinel[:-1]]
                    repeat_coords = [i for i in p_coords if p_coords.count(i) > 1]

                    # Accept edge if it does not have repeat coordinates
                    if repeat_coords == []:
                        repeat = False
                    # Ban the edge causing repeat coordinates and repeat
                    else:
                        repeat = True
                        first = p_coords.index(repeat_coords[0])
                        second = p_coords.index(repeat_coords[0], first + 1)
                        forbidden_edges.append(
                            (path_to_sentinel[second - 1], path_to_sentinel[second])
                        )

        except nx.NetworkXNoPath as _:
            path_to_sentinel = []

        # Remove sentinel
        infinity_subgraph.remove_node(sentinel)
        if repeat is False:
            break

    return path_to_sentinel[:-1]


###################
# PATH MANAGEMENT #
###################
def id_conflict_infinity(
    mgraph: MetaGraph,
    infinity_subgraph: nx.Graph,
    p: list[int],
    mgraph_to_zx_ids: dict[int, int],
    zx_to_mgraph_ids: dict[int, list[int]],
    forbid_coords: set[StandardCoord] = set(),
    pre_existing_clashes: set[StandardCoord] = set(),
    skip_ids: set[int] = set(),
    include_alt_path: bool = True,
    inputs: list[int] = [],
) -> tuple[int | None, list[int] | None]:
    """Identify the specific source of a conflict between a path and infinity paths.

    Args:
        mgraph: The `MetaGraph` for the current build.
        infinity_subgraph: A subgraph of the `MetaGraph` filtered for nodes infinity paths can use.
        p: An arbitrary path to test against infinities (can be an infinity itself).
        mgraph_to_zx_ids: A mapping where each MGRAPH ID is linked to its corresponding ZX ID.
        zx_to_mgraph_ids: A mapping where each ZX ID is linked to corresponding MGRAPH IDs.
        forbid_coords (optional): Coordinates to avoid.
        pre_existing_clashes (optional): Coordinates previously identified as problematic.
        skip_ids (optional): A set with IDs for which to ignore their corresponding infinities.
        include_alt_path (optional): Whether to include an coords of `p` in clashes to avoid.
        inputs: A list of spiders formally declared as graph inputs.

    """
    # Identify conflict
    potential_path_coords = {mgraph.g.nodes[i]["coords"] for i in p}

    # Identify the conflicting infinity
    for k, v in mgraph.infinity_coords.items():
        # Skip non-applicable IDs
        if k in skip_ids:
            continue

        # Add infinity coords for current ID to pre-existing clashes
        other_inf_coords = mgraph.get_flat_infinity_coords(
            skip_ids=tuple([*[i for i in skip_ids], k])
        )
        clashes = pre_existing_clashes & set(v)

        # Find alternative infinity path for current ID if it has clashes
        if len(clashes) > 0:
            # Identify all twins of source for current path
            bgraph_id = mgraph_to_zx_ids[k]
            k_twins = zx_to_mgraph_ids[bgraph_id]

            # Find alternative infinity path starting at any valid twin source
            clashes = (
                forbid_coords | potential_path_coords
                if include_alt_path is True
                else pre_existing_clashes
            )
            alt_path = get_infinity_p(
                mgraph,
                infinity_subgraph,
                mgraph_u_ids=k_twins,
                forbid_coords=clashes | other_inf_coords,
                infinity_policy=False if bgraph_id in inputs else True,
            )

            # Return current ID if it allows an alternative path
            if len(alt_path) > 1:
                return k, alt_path

    # Return false if identification fails
    return None, None


def replace_conflict_infinity(
    mgraph: MetaGraph,
    p: list[int],
    conflict_id: int,
    alt_path: list[int],
    mgraph_u_ids=list[int],
    mgraph_v_ids=list[int],
) -> set[StandardCoord] | set:
    """Replace an infinity path for a given node and check conflicts with other infinities.

    Args:
        mgraph: The `MetaGraph` for the current build.
        p: An arbitrary path to test against infinities (can be an infinity itself).
        conflict_id: A MGRAPH ID with identified conflicts.
        alt_path: The alternative infinity path for `conflict_id`.
        mgraph_u_ids (optional): Source IDs for the current edge (to ignore when re-testing for conflicts).
        mgraph_v_ids (optional): Target IDs for the current edge (to ignore when re-testing for conflicts).

    """
    mgraph.infinity_coords[conflict_id] = [mgraph.g.nodes[i]["coords"] for i in alt_path]
    return mgraph.check_infinity_clashes(p, u_ids=mgraph_u_ids, v_ids=mgraph_v_ids)
