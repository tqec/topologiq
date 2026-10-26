"""Symbolic operations to assist `MetaGraph` creation and management.

Usage:
    Call any function/class from a separate script.

"""

import networkx as nx
import numpy as np

from topologiq.utils.classes import StandardCoord


##############
# INFERENCES #
##############
def pipe_kind_inference(
    bgraph: nx.Graph,
    u: int,
    v: int,
) -> tuple[StandardCoord, StandardCoord, str]:
    """Infer the pipe kind between two cubes.

    Args:
        bgraph: A BGRAPH as extracted from an MGRAPH.
        u: And ID to override the ID of the source cube.
        v: And ID to override the ID of the target cube.
        is_hadamard: Whether the pipe is a Hadamard pipe.

    """

    # Health checks
    if not bgraph.has_node(u) or not bgraph.has_node(v):
        raise ValueError("ERROR. Cannot infer pipe kind. Source and target must exist.")
    if not bgraph.has_edge(u, v) and not bgraph.has_edge(v, u):
        raise ValueError("ERROR. Cannot infer pipe kind. Source and target are not connected.")
    if not bgraph.nodes[u]["coords"] or not bgraph.nodes[v]["coords"]:
        raise ValueError("ERROR. Cannot infer pipe kind. Source and target must have coordinates.")

    # Determine base kind
    is_hadamard = bgraph[u][v]["e_type"] == "HADAMARD"
    base_id, end_id = (u, v) if bgraph.nodes[u]["coords"] < (bgraph.nodes[v]["coords"]) else (v, u)
    head_coords = bgraph.nodes[base_id]["coords"]
    tail_coords = bgraph.nodes[end_id]["coords"]
    base_kind = bgraph.nodes[base_id]["zx_block"].kind

    # Determine pipe direction
    directional_axis = np.array(np.nonzero(np.array(head_coords) - np.array(tail_coords))).item()

    # Exchange base_kind for kind of immediately adjacent block if base cube is a port
    if base_kind in ["OOO", "YYO", "YYI", "YYM", "TTO", "TTI", "TTM"]:
        if is_hadamard:
            move = np.array(tail_coords) - np.array(head_coords)
            base_kind = rotate_pipe(bgraph.nodes[end_id]["zx_block"].kind, move)
        else:
            base_kind = bgraph.nodes[end_id]["zx_block"].kind

    # Write foundational pipe kind
    pipe_kind = base_kind[:directional_axis] + "O" + base_kind[directional_axis + 1 :]

    # Append Hadamard symbol if applicable
    if is_hadamard:
        pipe_kind += "H"

    return head_coords, tail_coords, pipe_kind


#########################
# BLOCK TRANSFORMATIONS #
#########################
def rotate_pipe(kind: str, move: StandardCoord) -> str:
    """Rotate a pipe around its length.

    This function enables pipe rotation by using the exit marker in their kind
    to create a rotational matrix, which is then used to rotate the original kind
    using symbolic multiplication.

    Args:
        kind: the kind of the block that needs rotation.
        move: The (x, y, z) displacement between current and target position.

    Returns:
        rot_k: a kind with the rotation incorporated into the new name.

    """

    h_flag = False
    if "H" in kind:
        h_flag = True
        kind.replace("H", "")

    # Build rotation matrix based on the direction of the move vector
    idxs = [0, 1, 2]
    idxs.remove(int(np.nonzero(move)[0]))

    new_matrix = {
        int(np.nonzero(move)[0]): np.eye(3, dtype=int)[int(np.nonzero(move)[0])],
        idxs[0]: np.eye(3, dtype=int)[idxs[1]],
        idxs[1]: np.eye(3, dtype=int)[idxs[0]],
    }

    rot_matrix = np.array([new_matrix[0], new_matrix[1], new_matrix[2]])

    # Rotate kind
    rot_k = ""
    for r in rot_matrix:
        entry = ""
        for j, ele in enumerate(r):
            entry += abs(int(ele)) * kind[j]
        rot_k += entry

    if h_flag:
        rot_k += "H"

    return rot_k
