"""Utilities to assist the calculation of gravity points for core algorithmic tasks.

Usage:
    Call any function/class from a separate script.

"""

import numpy as np

from topologiq.core.mgraph import MetaGraph
from topologiq.utils.euclidean import get_euclidean


def get_distance_to_gravity_point(p: list[int], mgraph: MetaGraph) -> float:
    """Determine distance between the target block and the centre of the taken MGRAPH (BGRAPH)."""
    x_mean: float = np.mean(list(mgraph.taken_coords_by_axis["x"]))
    y_mean: float = np.mean(list(mgraph.taken_coords_by_axis["y"]))
    z_mean: float = np.mean(list(mgraph.taken_coords_by_axis["z"]))
    centre_coords: tuple[float, float, float] = (x_mean, y_mean, z_mean)
    d_v_to_centre = get_euclidean(mgraph.g.nodes[p[-1]]["coords"], centre_coords)

    return d_v_to_centre
