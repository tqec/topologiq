"""Utilities to assist the definition and value calculation of candidate paths.

Usage:
    Call any function/class from a separate script.

"""

from dataclasses import dataclass, field

from topologiq.utils.classes import StandardCoord


@dataclass(order=True)
class CandidatePath:
    """A path between the cubes corresponding to two nodes/spiders in the input ZX graph."""

    path: list[int] = field(compare=False)
    u_meta: dict[str, int] = field(compare=False)
    v_meta: dict[str, int] = field(compare=False)
    infinity_replace: dict[int, list[StandardCoord]] = field(compare=False)
    weights: list[int | float] = field(compare=False)
    value: float = field(init=False, compare=True)

    def __post_init__(self):
        # Discount length of path
        path_len_penalty = (len(self.path) - 1) * self.weights[0]

        # Discount length of infinity path
        infinity_path_len_penalty = len(self.v_meta["infinity_p"]) * -0.1

        # Nudge up/side/downwards depending on row difference
        z_push = 0
        if len(self.u_meta) > 0 and len(self.v_meta) > 0:
            z = self.v_meta["coords"][2]
            row_diff = self.v_meta["row"] - self.u_meta["row"]
            z_push = max(z, 1) * (1 if row_diff > 0 else -1)

            if self.v_meta["force_down"] is True:
                z_push = z * -3

        # Gravity
        gravity = self.v_meta["d_to_centre"] * -2 if self.v_meta["zx_type"] != "O" else 2

        # Calculate net value
        self.value = path_len_penalty + infinity_path_len_penalty + gravity + z_push
