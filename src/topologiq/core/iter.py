"""Miscellaneous utilities to assist iteration acccounting in core algorithmic tasks.

Usage:
    Call any function/class from a separate script.

"""

from topologiq.core.gravity import get_distance_to_gravity_point
from topologiq.core.mgraph import MetaGraph


def pack_iter_meta(
    mgraph: MetaGraph,
    p: list[int],
    u_pack: tuple[int, list[int], list[int]],
    v_pack: tuple[int, list[int], list[int]],
    zx_trackers: tuple[dict, dict, dict, dict],
) -> tuple[dict[str, int], dict[str, int]]:
    """Pack relevant object characteristics into meta-dictionaries."""

    # Unpack incoming variable packs
    types, qubits, rows, t_patterns = zx_trackers
    u, u_infinity_p, u_twins = u_pack
    v, v_infinity_p, v_twins = v_pack

    # Get distance between target and gravity point
    d_v_to_centre = get_distance_to_gravity_point(p, mgraph)

    # Package info of source and target needed in the value function
    u_meta: dict[str, int] = {
        "zx_type": types[u],
        "qubit": qubits[u] if u in qubits else None,
        "row": rows[u] if u in rows else None,
        "coords": mgraph.g.nodes[p[0]]["coords"],
        "infinity_p": u_infinity_p,
        "twins": u_twins,
        "d_to_centre": None,
    }
    v_meta: dict[str, int] = {
        "zx_type": types[v],
        "qubit": qubits[v] if v in qubits else None,
        "row": rows[v] if v in rows else None,
        "coords": mgraph.g.nodes[p[-1]]["coords"],
        "infinity_p": v_infinity_p,
        "twins": v_twins,
        "d_to_centre": d_v_to_centre,
        "force_down": True if v in t_patterns else False,
    }

    return u_meta, v_meta
