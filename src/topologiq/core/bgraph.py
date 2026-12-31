"""`BlockGraph` creation and management.

This file contains classes and methods that extract a `BlockGraph` from
a `MetaGraph`. The resulting BGRAPH can be an intermediate step in a build
process, or the final output of a lattice surgery. The class also has
additional methods that enable post-processing of the BGRAPH.

Usage:
    Call the main `MetaGraph` class programmatically from a separate script.

"""

import logging
from itertools import pairwise
from pathlib import Path
from typing import Any

import networkx as nx

from topologiq.core.mgraph import MetaGraph
from topologiq.core.symbolic import pipe_kind_inference
from topologiq.utils.time import datetime_manager
from topologiq.vis.draw import BlockGraphVisualiser, VisualiserState

#########
# PATHS #
#########
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
OUTPUT_DIR = REPO_ROOT / "output/"
MEDIA_DIR = REPO_ROOT / "output/media"


################
# VERIFICATION #
################
# bloq's names for block kinds that differ from Topologiq's
BLOQ_KINDS = {"OOO": "Port", "YYO": "Y", "TTO": "T"}
# Conditional T-gate cap -> bloq's selective cap: measure Y if the parity is 1, else X
BLOQ_CAPS = {"XZ*": "YX", "ZX*": "YX"}
BLOQ_DIRECTIONS = {(1, 0, 0): "+X", (-1, 0, 0): "-X", (0, 1, 0): "+Y", (0, -1, 0): "-Y"}


##########
# LOGGER #
##########
logger = logging.getLogger(__name__)


#######################
# OUTER GRAPH MANAGER #
#######################
class BlockGraph:
    """Extract and enable usage of a `BlockGraph`."""

    def __init__(
        self,
        mgraph: MetaGraph,
        build_data: dict[str, Any],
        graph_name: str = "computation",
        verbose: bool = True,
        **kwargs,
    ):
        """Initialise a BGRAPH from an MGRAPH."""

        # Start timer
        self.t_1, self.duration = datetime_manager()
        if verbose is True:
            logger.info("FORMALISING BGRAPH.")

        # Direct assignations
        self.name = graph_name
        self.mgraph = mgraph
        self.build_data = build_data
        self.verbose = verbose
        self._kwargs = kwargs

        # Stat trackers
        self.num_patch_x, self.num_patch_y = (None, None)
        self.num_merges, self.num_physical_qubits = (None, None)

        # Clean input/base ZX graph
        self.extract_input_zx_graph()

        # Extract BGRAPH from MGRAPH
        self.extract_bgraph()

        # End timer
        _, self.duration = datetime_manager(t_1=self.t_1)
        if self.verbose is True:
            logger.info("└─ %ss.\n", self.duration)

    def extract_input_zx_graph(self):
        """Create a clean input ZX graph from the received base_graph."""

        self.input_zx_graph: nx.Graph = self.build_data["base_graph"].copy()
        rm_edges = [(u, v) for u, v, faux in self.input_zx_graph.edges(data="faux") if faux is True]
        self.input_zx_graph.remove_edges_from(rm_edges)

    def extract_bgraph(self):
        """Extract the BGRAPH from the MGRAPH."""

        # Extract MGRAPH subgraph with completed spiders/blocks and corresponding edges
        frozen_bgraph = self.mgraph.g.subgraph(self.mgraph.taken_ids)
        self.bgraph = nx.Graph(frozen_bgraph)

        # Remove superflous edges
        rm_edges = [
            (u, v)
            for u, v, attrs in self.bgraph.edges(data=True)
            if attrs["taken"] is False or attrs["faux"] is True
        ]
        for u, v in rm_edges:
            self.bgraph.remove_edge(u, v)

        # Infer pipe kinds
        for u, v in self.bgraph.edges:
            if self.bgraph[u][v]["kind"] is None:
                head_coords, tail_coords, pipe_kind = pipe_kind_inference(self.bgraph, u, v)
                self.bgraph[u][v]["head_coords"] = head_coords
                self.bgraph[u][v]["tail_coords"] = tail_coords
                self.bgraph[u][v]["kind"] = pipe_kind

        # Calculate stats
        self._get_volume()

    def get_stats(self, code_distance: int = 7):
        """Calculate key statistics about the BGRAPH."""
        if self.verbose is True:
            logger.info("├── Calculating BGRAPH stats.")

        # Volume
        self.verbose = False
        self._get_volume()
        self.verbose = True

        # Surface
        self._get_num_patches()

        # Qubit counts
        self._get_num_physical_qubits(code_distance=code_distance)

        if self.verbose is True:
            logger.info("│   └── Volume: %s.", self.volume)
            logger.info("│   └── Num patches: %s-by-%s.", self.num_patch_x, self.num_patch_y)
            logger.info("│   └── Num physical qubits: %s.", self.num_physical_qubits)

    def vis(self, embedded=False, is_final_vis=True):
        """Visualise the MGRAPH and BGRAPH."""

        # Define overlay strategy
        overlay_layout_mode = (
            "nx-fruchterman_reingold"
            if self._kwargs["graph_traverse_mode"] == "bfs-cycles"
            else "zx"
        )

        # Build the state to use in visualiser
        vis_state = VisualiserState(
            self.bgraph,
            self.mgraph.bounds,
            self.mgraph.infinity_coords,
            self.input_zx_graph,
            self.build_data["to_zx_ids"],
            self.build_data["complete_edges"],
            self.build_data["qubits"],
            self.build_data["rows"],
            self.build_data["phases"],
            self.build_data["curr_edge_ids"],
            self.build_data["is_cross"],
            self.build_data["msc_blocks"],
            is_final_vis=self.build_data["is_final_vis"],
            iter_fail=self.build_data["iter_fail"],
            overlay_layout_mode=overlay_layout_mode,
            pop_visualisation=self._kwargs["debug"] > 1 or is_final_vis,
            animate=self._kwargs["animate"],
        )

        # Visualise
        visualiser = BlockGraphVisualiser(vis_state)
        visualiser.build_layout()

        # Pop visualisation open if not running in embedded mode (UX)
        if not embedded:
            visualiser.show()

        # Return visualiser anyway
        return visualiser

    def verify(self, expected) -> bool:
        """Check with bloq that the BGRAPH a given ZX graph.

        Returns True on success. Raises ValueError if the maps differ or the layout is unphysical, and ImportError if the Rust extension is not installed.
        """
        try:
            import verification  # noqa: PLC0415 (optional dependency)
        except ImportError as e:
            raise ImportError("Run `pip install ./rust/verification` to use verify().") from e

        inputs, outputs = list(expected.inputs()), list(expected.outputs())
        ports = {
            data["zx_id"]: data["coords"]
            for _, data in self.bgraph.nodes(data=True)
            if data["zx_block"].kind == "OOO"
        }
        if set(ports) != set(inputs + outputs):
            raise ValueError("verify() needs every input and output to be a boundary vertex.")

        vertices = [
            (v, int(expected.type(v)), expected.phase(v).numerator, expected.phase(v).denominator)
            for v in expected.vertices()
        ]
        edges = [(*expected.edge_st(e), int(expected.edge_type(e)) == 2) for e in expected.edges()]
        return verification.verify(
            self._to_blog(inputs),
            vertices,
            edges,
            inputs,
            outputs,
            [ports[v] for v in inputs],
            [ports[v] for v in outputs],
        )

    def _to_blog(self, inputs: list[int]) -> str:
        """Write the BGRAPH, with its T-gate feed-forward, in bloq's BLOG text format."""
        ids = {n: i for i, n in enumerate(self.bgraph.nodes)}
        cap_kinds, actions = self._t_feed_forward(ids)

        lines = ["BLOG 1.0"]
        for n, data in self.bgraph.nodes(data=True):
            kind = data["zx_block"].kind
            kind = cap_kinds.get(n, BLOQ_KINDS.get(kind, kind))
            x, y, z = data["coords"]
            role = ""
            if kind == "Port":
                role = " role=input" if data["zx_id"] in inputs else " role=output"
            lines.append(f"{ids[n]}: {kind} [{x},{y},{z}]{role}")
        for u, v, e_type in self.bgraph.edges(data="e_type"):
            arrow = "-H>" if e_type == "HADAMARD" else "->"
            lines.append(f"{ids[u]} {arrow} {ids[v]}")
        # bloq compares against outcome 0 of every measurement. For a Y cap above its cube (a
        # measurement) that applies S†, so add the Pauli-frame Z that turns it into S.
        for n, data in self.bgraph.nodes(data=True):
            if data["zx_block"].kind == "YYO":
                (cube,) = self.bgraph.neighbors(n)
                if self.bgraph.nodes[cube]["coords"][2] < data["coords"][2]:
                    actions.append(f"feedback Z {ids[n]}")
        return "\n".join(lines + actions) + "\n"

    def _t_feed_forward(self, ids: dict[int, int]) -> tuple[dict[int, str], list[str]]:
        """Get the cap kind and the BLOG actions for every T gate."""
        base = self.input_zx_graph
        # winner_paths = self.build_data["winner_paths"]
        cap_kinds, actions = {}, []

        for k, (gadget, cap) in enumerate(sorted(self.build_data["conditionals"].items())):
            others = [v for v in base.neighbors(gadget) if v != cap]
            (resource,) = [v for v in others if base.nodes[v]["zx_block"].zx_type == "T"]
            qubit_side = [v for v in others if v != resource]
            route = self._t_to_qubit_route(qubit_side[0], gadget, resource)
            cap_block = self._end_block(gadget, cap)
            winner_paths = self.build_data["winner_paths"]

            cap_path = winner_paths.get((gadget, cap)) or winner_paths[(cap, gadget)]
            if cap_path[0] != cap_block:
                cap_path = cap_path[::-1]
            if not set(cap_path) & set(route):
                # The cap is on a twin of the gadget cube. `winner_paths` does not store the pipes
                # between twins, so follow them in the BGRAPH.
                cap_path = nx.shortest_path(self.bgraph, cap_path[-1], route[0])
            gadget_cube = next(n for n in cap_path if n in route)
            target = self._first_z_measurement(route, gadget_cube, ids)
            cap_kinds[cap_block] = BLOQ_CAPS[self.bgraph.nodes[cap_block]["zx_block"].kind]
            actions.append(f"m{k} = measure {target}")
            actions.append(f"resolve {ids[cap_block]} if m{k}")

        return cap_kinds, actions

    def _first_z_measurement(self, route: list[int], start: int, ids: dict[int, int]):
        """Get the BLOG target of the first measurement, from `start` on, of the T state's Z."""
        nodes = self.bgraph.nodes

        def top_measures(n: int, pauli: str) -> bool:
            kind, height = nodes[n]["zx_block"].kind, nodes[n]["coords"][2]
            is_closed = all(nodes[m]["coords"][2] <= height for m in self.bgraph.neighbors(n))
            return is_closed and kind in ("XZX", "ZXX", "XZZ", "ZXZ") and kind[2] == pauli

        carried = "Z"
        for a, b in pairwise(route):
            # A Hadamard pipe exchanges X and Z
            is_hadamard = self.bgraph.edges[a, b]["e_type"] == "HADAMARD"
            carried_at_b = {"X": "Z", "Z": "X"}[carried] if is_hadamard else carried
            step = tuple(q - p for p, q in zip(nodes[a]["coords"], nodes[b]["coords"]))
            if route.index(a) >= route.index(start) and step in BLOQ_DIRECTIONS:
                # A horizontal pipe measures the Pauli opposite to its cubes' top face
                if nodes[a]["zx_block"].kind[2] != carried:
                    return f"{ids[a]} -> {BLOQ_DIRECTIONS[step]}"
                # Otherwise the carried Pauli can be read from the top of either cube
                if top_measures(a, carried):
                    return str(ids[a])
                if top_measures(b, carried_at_b):
                    return str(ids[b])
            carried = carried_at_b
        raise ValueError("Unphysical Tz layout: nothing on the route measures the needed parity.")

    def _end_block(self, gadget: int, v: int) -> int:
        """Get the block of ZX vertex `v` at the end of its path to `gadget`."""
        winner_paths = self.build_data["winner_paths"]
        if (gadget, v) in winner_paths:
            return winner_paths[(gadget, v)][-1]
        return winner_paths[(v, gadget)][0]

    def _pipe_bits(self, n: int, neighbor: int):
        """Get the bits (X, Z) of a pipe in a correlation surface, as seen from block `n`.

        A surface is an integer with two bits per pipe. A Hadamard pipe exchanges X and Z.
        """
        for i, (u, v, e_type) in enumerate(self.bgraph.edges(data="e_type")):
            if {u, v} == {n, neighbor}:
                x, z = 1 << (2 * i), 1 << (2 * i + 1)
                return (z, x) if e_type == "HADAMARD" and n == v else (x, z)

    def _t_to_qubit_route(self, data: int, gadget: int, resource: int) -> list[int]:
        """Get the blocks from the T-state block to the qubit block, along the winner paths."""
        winner_paths = self.build_data["winner_paths"]
        union = nx.Graph()  # blocks of both routes, joined
        ends = {}  # ZX vertex -> block at a route end
        for u, v in [(data, gadget), (gadget, resource)]:
            path = winner_paths.get((u, v)) or winner_paths.get((v, u))
            if path is None:
                raise ValueError(f"Topologiq stored no route for ZX edge {(u, v)}.")
            nx.add_path(union, path)
            for n in (path[0], path[-1]):
                ends[self.build_data["to_zx_ids"][n]] = n
        return nx.shortest_path(
            union, ends[resource], ends[data]
        )  # This is extraneous, but sufficient

    def _get_volume(self):
        """Calculate BGRAPH volume."""
        if self.verbose is True:
            logger.info("├── Calculating BGRAPH volume.")
        self.volume = len([i for i, b in self.bgraph.nodes(data="zx_block") if b.zx_type != "O"])
        if self.verbose is True:
            logger.info("│   └── Volume: %s.", self.volume)

    def _get_num_patches(self):
        """Get the number of surface code patches across X and Y."""
        self.num_patch_x, self.num_patch_y = (self.mgraph.bounds.x + 1, self.mgraph.bounds.y + 1)
        self.num_patch_total = self.num_patch_x * self.num_patch_y

    def _get_num_merges(self):
        """Get the number of internal merges needed to connect all surface code patches."""
        self.num_merges = 2 * self.num_patch_total - self.num_patch_x - self.num_patch_y

    def _get_num_physical_qubits(self, code_distance: int = 7) -> int:
        """Calculate the number of qubits a computation takes."""

        if self.num_patch_total is None:
            self._get_num_patches()

        if self.num_merges is None:
            self._get_num_merges()

        self.num_physical_qubits = self.num_patch_total * (
            2 * code_distance**2 - 1
        ) + self.num_merges * (2 * code_distance + 1)

        # def get_num_physical_qubits(bgraph: BlockGraph, code_distance: int = 11) -> int:
        # """Calculate the number of qubits a computation takes."""

    def _get_cubes(self) -> dict[int, dict[str, tuple[int, int, int] | str]]:
        """Get a dictionary with the IDs, positions, and kinds of all cubes in BGRAPH."""
        cubes = {}
        for i, attrs in self.bgraph.nodes(data=True):
            cubes[i] = {"coords": attrs["coords"], "kind": attrs["zx_block"].kind}
        return cubes

    def _get_pipes(self) -> dict[int, dict[str, tuple[int, int, int] | str]]:
        """Get a dictionary with source and target info, as well as pipe kind, for all pipes BGRAPH."""
        pipes = {}
        for u, v, attrs in self.bgraph.edges(data=True):
            pipes[(u, v)] = {
                "head_coords": attrs["head_coords"],
                "tail_coords": attrs["tail_coords"],
                "kind": attrs["kind"],
            }
        return pipes

    def _get_blocks(
        self,
    ) -> tuple[
        dict[int, dict[str, tuple[int, int, int] | str]],
        dict[int, dict[str, tuple[int, int, int] | str]],
    ]:
        """Get dictionaries summarising the information of all cubes and pipes in BGRAPH."""
        cubes = self._get_cubes()
        pipes = self._get_pipes()
        return cubes, pipes
