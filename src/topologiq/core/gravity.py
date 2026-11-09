"""Utilities to assist the calculation of gravity points for core algorithmic tasks.

Usage:
    Call any function/class from a separate script.

"""

import numpy as np

from topologiq.core.mgraph import MetaGraph
from topologiq.utils.euclidean import get_euclidean


def get_distance_to_gravity_point(
    mgraph: MetaGraph,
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
        cycle_coords = []
        for cycle in nx_cycles:
            if v in cycle:
                for i in cycle:
                    i_coords = [mgraph.g.nodes[k]["coords"] for k in to_mgraph_ids[i]]
                    cycle_coords.extend(i_coords)
                cycle_coords = np.array(cycle_coords)
                x_mean: float = np.mean(cycle_coords[:, 0])
                y_mean: float = np.mean(cycle_coords[:, 1])
                z_mean: float = np.mean(cycle_coords[:, 2])
                break
        if len(cycle_coords) == 0:
            x_mean: float = np.mean(list(mgraph.taken_coords_by_axis["x"]))
            y_mean: float = np.mean(list(mgraph.taken_coords_by_axis["y"]))
            z_mean: float = np.mean(list(mgraph.taken_coords_by_axis["z"]))
        centre_coords: tuple[float, float, float] = (x_mean, y_mean, z_mean)

    d_v_to_centre = get_euclidean(mgraph.g.nodes[mgraph_v]["coords"], centre_coords)

    return d_v_to_centre
