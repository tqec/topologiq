"""Utilities to assist calculation of Euclidean distances.

Usage:
    Call any function/class from a separate script.

"""

from functools import lru_cache

import numpy as np


###################
# SIMPLE DISTANCE #
###################
@lru_cache
def get_euclidean(
    centre_coords: tuple[float | int, float | int, float | int],
    v_coords: tuple[float | int, float | int, float | int],
) -> float:
    """Calculate the Euclidean distance between any two (x, y, z) coordinates.

    Args:
        centre_coords: Any arbitrary (x, y, z) point in the 3D space.
        v_coords: The (x, y, z) coordinates for another point in the #D space, typically a block.

    Returns:
        int: The Euclidean distance between the given coordinates.

    """
    return np.linalg.norm(np.array(centre_coords) - np.array(v_coords))
