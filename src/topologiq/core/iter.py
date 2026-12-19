"""Miscellaneous utilities to assist iteration acccounting in core algorithmic tasks.

Usage:
    Call any function/class from a separate script.

"""

from typing import Any

import networkx as nx

from topologiq.core.blocks import ZXBlock
from topologiq.core.gravity import get_distance_to_gravity_point
from topologiq.core.mgraph import MetaGraph
from topologiq.utils.classes import StandardCoord


def get_edge_meta(
    base_graph, u: int, v: int, complete_ids: set[int], complete_edges: set[tuple[int, int]]
) -> tuple[bool, bool, list[int] | None, set[int], dict[int, list[StandardCoord]]]:
    """Update iteration meta applicable to whole edge."""

    # Hadamard and cross edge flags
    is_hdm = base_graph.edges[u, v]["e_type"] == "HADAMARD"
    is_cross = (u in complete_ids and v in complete_ids) and ((u, v) not in complete_edges)

    # Clean iter outcomes
    winner_p = None
    p_coords: set[int] = {}
    infinity_replace: dict[int, list[StandardCoord]] = {}

    return is_hdm, is_cross, winner_p, p_coords, infinity_replace


def get_u_meta(
    base_graph: nx.Graph, u: int, to_mgraph_ids: dict[int, list[int]]
) -> tuple[list[int], ZXBlock, str]:
    """Update iteration meta specific to the source node."""
    mgraph_u_ids = to_mgraph_ids[u]
    u_zx_block = base_graph.nodes[u]["zx_block"]
    u_zx_type = u_zx_block.zx_type
    return mgraph_u_ids, u_zx_block, u_zx_type


def get_v_meta(
    mgraph: MetaGraph, base_graph: nx.Graph, v: int, to_mgraph_ids: dict[int, list[int]]
) -> tuple[list[int], ZXBlock, str, set[int]]:
    """Update iteration meta specific to the target node."""
    mgraph_v_ids = to_mgraph_ids[v]
    v_zx_block = base_graph.nodes[v]["zx_block"]
    v_zx_type = v_zx_block.zx_type
    valid_target_ids = {
        i
        for i in mgraph.get_ids_by_type(v_zx_block.zx_type)
        if i not in mgraph.taken_ids and mgraph.g.nodes[i]["coords"] not in mgraph.taken_coords
    }
    return mgraph_v_ids, v_zx_block, v_zx_type, valid_target_ids


def get_loop_meta(
    v: int, t_pats: dict[int, list[tuple[int, int]]], is_cross: bool
) -> tuple[int, int, int]:
    """Update iteration meta defining iteration loop limits."""
    d = 2 if v in t_pats else 1
    max_d = 20 if is_cross is False else 1
    return d, d, max_d


def pack_iter_meta(
    mgraph: MetaGraph,
    p: list[int],
    graph_pack: tuple[list[list[int]] | None, dict[int, int], dict[int, list[int]]],
    u_pack: tuple[int, list[int], list[int]],
    v_pack: tuple[int, list[int], list[int]],
    zx_trackers: tuple[dict, dict, dict, dict],
) -> tuple[dict[str, int], dict[str, int]]:
    """Pack relevant object characteristics into meta-dictionaries."""

    # Unpack incoming variable packs
    types, qubits, rows, inputs, t_pats = zx_trackers
    nx_cycles, _, to_mgraph_ids = graph_pack
    u, u_infinity_p, u_twins, u_infinity_p_down = u_pack
    v, v_infinity_p, v_twins, v_infinity_p_down = v_pack

    # Get distance between target and gravity point
    d_v_to_centre = get_distance_to_gravity_point(
        mgraph, u, v, p, nx_cycles=nx_cycles, to_mgraph_ids=to_mgraph_ids
    )

    # Package info of source and target needed in the value function
    u_meta: dict[str, int] = {
        "zx_type": types[u],
        "qubit": qubits[u] if u in qubits else None,
        "row": rows[u] if u in rows else None,
        "coords": mgraph.g.nodes[p[0]]["coords"],
        "infinity_p": u_infinity_p,
        "infinity_p_down": u_infinity_p_down,
        "twins": u_twins,
        "d_to_centre": None,
    }
    v_meta: dict[str, int] = {
        "zx_type": types[v],
        "qubit": qubits[v] if v in qubits else None,
        "row": rows[v] if v in rows else None,
        "coords": mgraph.g.nodes[p[-1]]["coords"],
        "infinity_p": v_infinity_p,
        "infinity_p_down": v_infinity_p_down,
        "twins": v_twins,
        "d_to_centre": d_v_to_centre,
        "force_down": True if (v in t_pats or v in inputs) else False,
    }

    return u_meta, v_meta
