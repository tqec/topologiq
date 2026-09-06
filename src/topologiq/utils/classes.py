"""Quick classes for auxiliary objects used across Topologiq.

Usage:
    Call any required class from a separate script.

"""

from __future__ import annotations

from dataclasses import dataclass

###############
# QUICK TYPES #
###############
StandardCoord = tuple[int, int, int]


#######
# AUX #
#######
@dataclass
class GraphBounds:
    """Class to initialise and hold graph boundaries."""

    x: int | None = None
    y: int | None = None
    z: None = None
