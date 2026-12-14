"""Utilities to assist the definition and value calculation of candidate paths.

Usage:
    Call any function/class from a separate script.

"""

from dataclasses import dataclass, field

from topologiq.utils.classes import StandardCoord


@dataclass(order=True)
class CandidatePath:
    """A path between the cubes corresponding to two nodes/spiders in the input ZX graph."""

    p: list[int] = field(compare=False)
    p_coords: list[StandardCoord] = field(compare=False)
    u_meta: dict[str, int] = field(compare=False)
    v_meta: dict[str, int] = field(compare=False)
    infinity_replace: dict[int, list[StandardCoord]] = field(compare=False)
    weights: dict[str, int | float] = field(compare=False)
    value: float = field(init=False, compare=True)

    def __post_init__(self):
        # Discount length of path
        path_len_penalty = (len(self.p) - 1) * self.weights["path_len_weight"]

        # Discount length of infinity path
        # infinity_path_len_penalty = len(self.v_meta["infinity_p"]) * -0.1
        infinity_path_len_penalty = 0

        # Nudge up/side/downwards depending on row difference
        z_push = 0
        if len(self.u_meta) > 0 and len(self.v_meta) > 0:
            v_z = self.v_meta["coords"][-1]
            row_diff = self.v_meta["row"] - self.u_meta["row"]
            z_push = max(v_z, 1) * (
                self.weights["zx_stretch"] if row_diff > 0 else -self.weights["zx_stretch"]
            )

            if self.v_meta["force_down"] is True:
                u_z = self.u_meta["coords"][-1]
                second_z = self.p_coords[1][-1]
                if u_z < second_z or u_z < v_z:
                    z_push = -10 * self.weights["zx_stretch"]
                else:
                    z_push = path_len_penalty

        # Gravity
        gravity = (
            self.v_meta["d_to_centre"] * -self.weights["gravity"]
            if self.v_meta["zx_type"] != "O"
            else self.weights["gravity"]
        )

        # Calculate net value
        self.value = path_len_penalty + infinity_path_len_penalty + gravity + z_push
