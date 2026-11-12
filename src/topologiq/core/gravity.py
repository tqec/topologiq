"""Utilities to assist the calculation of gravity points for core algorithmic tasks.

Usage:
    Call any function/class from a separate script.

"""

import numpy as np

from topologiq.core.mgraph import MetaGraph
from topologiq.utils.euclidean import get_euclidean


def get_distance_to_gravity_point(
    mgraph: MetaGraph,
    u: int,
    v: int,
    p: list[int],
    nx_cycles: list[list[int]] | None,
    to_mgraph_ids: dict[int, list[int]],
) -> float:
    """Determine distance between the target block and the centre of the taken MGRAPH (BGRAPH).

    Args:
        mgraph: The `MetaGraph` for the current build.
        u: The ZX source for the current edge.
        v: The ZX target for the current edge.
        p: The path from which to measure distance.
        nx_cycles: Any previously identified cycles in graph if applicable.
        to_mgraph_ids: Mapping of ZX to MGRAPH IDs.

    Returns:
        d_v_to_centre: Distance from target node of the incoming path and the graph's gravity centre.

    """
    mgraph_v = p[-1]
    if nx_cycles is None:
        x_mean: float = np.mean(list(mgraph.taken_coords_by_axis["x"]))
        y_mean: float = np.mean(list(mgraph.taken_coords_by_axis["y"]))
        z_mean: float = np.mean(list(mgraph.taken_coords_by_axis["z"]))
        centre_coords: tuple[float, float, float] = (x_mean, y_mean, z_mean)
    else:
        gravity_id = None
        for cycle in nx_cycles:
            if v in cycle:
                for k, i in enumerate(cycle):
                    if i in [u, v]:
                        continue
                    # If false then hasn't been placed
                    placed = to_mgraph_ids[i] != []
                    if placed:
                        pre_id = cycle[-1] if k == 0 else cycle[k - 1]
                        post_id = cycle[0] if k == len(cycle) - 1 else cycle[k + 1]
                        if to_mgraph_ids[pre_id] == [] or to_mgraph_ids[post_id] == []:
                            gravity_id = i
                if gravity_id is not None:
                    centre_coords = np.array(
                        np.array([mgraph.g.nodes[k]["coords"] for k in to_mgraph_ids[gravity_id]])
                    )
                    x_mean: float = np.mean(centre_coords[:, 0])
                    y_mean: float = np.mean(centre_coords[:, 1])
                    z_mean: float = np.mean(centre_coords[:, 2])
                break
        if gravity_id is None:
            x_mean: float = np.mean(list(mgraph.taken_coords_by_axis["x"]))
            y_mean: float = np.mean(list(mgraph.taken_coords_by_axis["y"]))
            z_mean: float = np.mean(list(mgraph.taken_coords_by_axis["z"]))
        centre_coords: tuple[float, float, float] = (x_mean, y_mean, z_mean)

    d_v_to_centre = get_euclidean(mgraph.g.nodes[mgraph_v]["coords"], centre_coords)

    return d_v_to_centre
