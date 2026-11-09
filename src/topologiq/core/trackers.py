"""Miscellaneous utilities to assist iteration acccounting in core algorithmic tasks.

Usage:
    Call any function/class from a separate script.

"""

from fractions import Fraction

import networkx as nx

from topologiq.core.candidate import CandidatePath
from topologiq.input.zx_manager import AugmentedZXGraph


def get_trackers_foundation(
    aug_zx: AugmentedZXGraph, base_graph: nx.Graph
) -> tuple[set[int], dict[int, int], dict[int, int]]:
    """Initialise foundational ZX trackers explicitly."""
    ids: set[int] = set(base_graph.nodes())
    qubits: dict[int, int] = aug_zx.qubits
    rows: dict[int, int] = aug_zx.rows
    return ids, qubits, rows


def get_trackers_i_o_phases(
    aug_zx: AugmentedZXGraph,
) -> tuple[list[int], list[int], dict[int, int | Fraction]]:
    """Initialise advanced ZX trackers explicitly."""
    inputs: list[int] = aug_zx.inputs
    outputs: list[int] = aug_zx.outputs
    phases: dict[int, int | Fraction] = aug_zx.phases.copy()
    return inputs, outputs, phases


def get_trackers_adjust(
    base_graph: nx.Graph,
) -> tuple[dict[int, str], dict[int, int], dict[int, int], dict[tuple[int, int], str]]:
    """Initialise adjusted ZX trackers explicitly."""
    types: dict[int, str] = {i: b.zx_type for i, b in base_graph.nodes(data="zx_block")}
    degrees: dict[int, int] = {k: v for k, v in base_graph.degree()}
    pending: dict[int, int] = degrees.copy()
    e_types: dict[tuple[int, int], str] = {(u, v): t for u, v, t in base_graph.edges(data="e_type")}
    return types, degrees, pending, e_types


def get_trackers_derivative(ids: set[int]) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Initialise derivative ZX trackers explicitly."""
    base_graph_duplicates: dict[int, list[int]] = {k: [k] for k in ids}
    zx_to_mgraph_ids: dict[int, list[int]] = {k: [] for k in ids}
    return base_graph_duplicates, zx_to_mgraph_ids


def get_trackers_derivative_empty() -> tuple[dict[int, int], dict[tuple[int, int], set[int]]]:
    """Initialise empty derivative ZX trackers explicitly."""
    mgraph_to_zx_ids: dict[int, int] = {}
    forbidden_ids: dict[tuple[int, int], set[int]] = {}
    return mgraph_to_zx_ids, forbidden_ids


def get_trackers_bfs() -> tuple[bool, bool, int, dict[int, set[int]], dict[int, set[int]]]:
    """Initialise BFS management trackers explicitly."""
    is_hadamard: bool = False
    is_cross: bool = False
    max_z: int = 0
    pre: dict[int, set[int]] = {}
    post: dict[int, set[int]] = {}
    return is_hadamard, is_cross, max_z, pre, post


def get_trackers_bfs_completion() -> tuple[
    bool,
    set[int],
    set[tuple[int, int]],
    dict[tuple[int, int], CandidatePath],
]:
    """Initialise derivative ZX trackers explicitly."""
    winner_p: bool = None
    complete_ids: set[int] = set()
    complete_edges: set[tuple[int, int]] = set()
    winner_paths: dict[tuple[int, int], CandidatePath] = {}
    return winner_p, complete_ids, complete_edges, winner_paths


def get_trackers_s_gates(
    phases: dict[int, int | Fraction],
) -> tuple[set[int], dict[int, list[tuple[int, int]]], dict[int, int]]:
    """Initialise derivative ZX trackers explicitly."""
    s_gates: set[int] = {i for i, ph in phases.items() if ph == Fraction(1, 2)}
    s_pats: dict[int, list[tuple[int, int]]] = {}
    y_blocks: dict[int, int] = {}
    return s_gates, s_pats, y_blocks


def get_trackers_t_gates(
    phases: dict[int, int | Fraction],
) -> tuple[
    set[int],
    dict[int, list[tuple[int, int]]],
    dict[int, int],
    dict[int, int],
]:
    """Initialise derivative ZX trackers explicitly."""
    t_gates: set[int] = {i for i, ph in phases.items() if ph == Fraction(1, 4)}
    t_pats: dict[int, list[tuple[int, int]]] = {}
    msc_blocks: dict[int, int] = {}
    conditionals: dict[int, int] = {}
    return t_gates, t_pats, msc_blocks, conditionals
